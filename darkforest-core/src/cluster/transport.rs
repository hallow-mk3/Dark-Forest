//! Distributed Cluster Transport Layer
//!
//! Provides point-to-point and peer-to-peer transport primitives for cluster nodes:
//! - `ChannelTransport`: In-memory multi-threaded message queues for local testing and multi-device nodes
//! - `TcpTransport`: Cross-node TCP network sockets for multi-machine physical clusters

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Abstract peer-to-peer transport between cluster ranks.
pub trait Transport: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn send_to(&self, dest_rank: usize, data: &[f32]) -> Result<()>;
    fn recv_from(&self, src_rank: usize, expected_len: usize) -> Result<Vec<f32>>;
    fn barrier(&self) -> Result<()>;
}

// ============================================================================
// ChannelTransport (In-Memory Channel Hub for Fast Multi-Worker Simulation)
// ============================================================================

/// Shared message bus for local cluster simulation.
pub struct ChannelHub {
    pub world_size: usize,
    senders: HashMap<(usize, usize), Sender<Vec<f32>>>,
    receivers: HashMap<(usize, usize), Mutex<Receiver<Vec<f32>>>>,
    barrier_tx: HashMap<usize, Sender<()>>,
    barrier_rx: HashMap<usize, Mutex<Receiver<()>>>,
    barrier_rel_tx: HashMap<usize, Sender<()>>,
    barrier_rel_rx: HashMap<usize, Mutex<Receiver<()>>>,
}

impl ChannelHub {
    /// Creates a complete interconnected hub for `world_size` processes.
    pub fn new(world_size: usize) -> Arc<Self> {
        let mut senders = HashMap::new();
        let mut receivers = HashMap::new();
        let mut barrier_tx = HashMap::new();
        let mut barrier_rx = HashMap::new();
        let mut barrier_rel_tx = HashMap::new();
        let mut barrier_rel_rx = HashMap::new();

        for src in 0..world_size {
            for dst in 0..world_size {
                let (tx, rx) = channel();
                senders.insert((src, dst), tx);
                receivers.insert((src, dst), Mutex::new(rx));
            }
            let (b_tx, b_rx) = channel();
            barrier_tx.insert(src, b_tx);
            barrier_rx.insert(src, Mutex::new(b_rx));

            let (br_tx, br_rx) = channel();
            barrier_rel_tx.insert(src, br_tx);
            barrier_rel_rx.insert(src, Mutex::new(br_rx));
        }

        Arc::new(Self {
            world_size,
            senders,
            receivers,
            barrier_tx,
            barrier_rx,
            barrier_rel_tx,
            barrier_rel_rx,
        })
    }

    /// Connects a specific rank to this hub.
    pub fn connect_rank(hub: Arc<Self>, rank: usize) -> ChannelTransport {
        assert!(rank < hub.world_size, "Rank out of range");
        ChannelTransport { hub, rank }
    }
}

/// Transport implementation backed by `ChannelHub`.
pub struct ChannelTransport {
    hub: Arc<ChannelHub>,
    rank: usize,
}

impl Transport for ChannelTransport {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.hub.world_size
    }

    fn send_to(&self, dest_rank: usize, data: &[f32]) -> Result<()> {
        if dest_rank >= self.hub.world_size {
            bail!("dest_rank {} out of bounds", dest_rank);
        }
        let key = (self.rank, dest_rank);
        let tx = self
            .hub
            .senders
            .get(&key)
            .ok_or_else(|| anyhow::anyhow!("Sender not found for key {:?}", key))?;
        tx.send(data.to_vec())
            .map_err(|e| anyhow::anyhow!("Failed to send to rank {}: {}", dest_rank, e))
    }

    fn recv_from(&self, src_rank: usize, expected_len: usize) -> Result<Vec<f32>> {
        if src_rank >= self.hub.world_size {
            bail!("src_rank {} out of bounds", src_rank);
        }
        let key = (src_rank, self.rank);
        let rx_mutex = self
            .hub
            .receivers
            .get(&key)
            .ok_or_else(|| anyhow::anyhow!("Receiver not found for key {:?}", key))?;
        let rx = rx_mutex.lock().unwrap();
        let buf = rx
            .recv()
            .map_err(|e| anyhow::anyhow!("Failed to recv from rank {}: {}", src_rank, e))?;
        if buf.len() != expected_len {
            bail!("Expected {} floats from rank {}, got {}", expected_len, src_rank, buf.len());
        }
        Ok(buf)
    }

    fn barrier(&self) -> Result<()> {
        if self.hub.world_size <= 1 {
            return Ok(());
        }
        if self.rank == 0 {
            for r in 1..self.hub.world_size {
                if let Some(rx_mutex) = self.hub.barrier_rx.get(&r) {
                    let rx = rx_mutex.lock().unwrap();
                    rx.recv_timeout(Duration::from_secs(5))
                        .map_err(|e| anyhow::anyhow!("Barrier timeout waiting for rank {}: {}", r, e))?;
                }
            }
            // Release all waiting worker ranks
            for r in 1..self.hub.world_size {
                if let Some(tx) = self.hub.barrier_rel_tx.get(&r) {
                    let _ = tx.send(());
                }
            }
        } else {
            // Signal arrival to rank 0
            if let Some(tx) = self.hub.barrier_tx.get(&self.rank) {
                tx.send(()).map_err(|e| anyhow::anyhow!("Barrier send failed: {}", e))?;
            }
            // Await release notification from rank 0
            if let Some(rx_mutex) = self.hub.barrier_rel_rx.get(&self.rank) {
                let rx = rx_mutex.lock().unwrap();
                rx.recv_timeout(Duration::from_secs(5))
                    .map_err(|e| anyhow::anyhow!("Barrier timeout awaiting release from rank 0: {}", e))?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// TcpTransport (Physical Cross-Node Sockets)
// ============================================================================

/// Network transport connecting physically separate cluster machines via TCP sockets.
pub struct TcpTransport {
    rank: usize,
    world_size: usize,
    connections: Mutex<HashMap<usize, TcpStream>>,
    _listener: Option<TcpListener>,
}

/// Maximum permissible payload size (256 MiB) for a single TCP frame header.
pub const MAX_TCP_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// Compute a 32-byte authentication digest from a shared cluster token and salt.
fn compute_auth_digest(token: &str, salt: u64) -> [u8; 32] {
    let mut h = [
        0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let salt_bytes = salt.to_le_bytes();
    for (i, &b) in token.as_bytes().iter().chain(salt_bytes.iter()).enumerate() {
        let idx = i & 7;
        let k = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(0x85eb_ca6b);
        h[idx] = h[idx].wrapping_add((b as u32) ^ k).rotate_left(13);
        h[(idx + 1) & 7] ^= h[idx].wrapping_mul(0xc2b2_ae35);
    }
    // Final diffusion rounds
    for r in 0..8usize {
        h[r] = h[r].wrapping_add(h[(r + 3) & 7]).rotate_left(11);
        h[(r + 5) & 7] ^= h[r].wrapping_mul(0x27d4_eb2d);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Constant-time 32-byte digest comparison.
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn send_handshake(stream: &mut TcpStream, my_rank: usize, auth_token: Option<&str>) -> Result<()> {
    stream.write_all(&(my_rank as u32).to_le_bytes())?;
    if let Some(tok) = auth_token {
        let digest = compute_auth_digest(tok, my_rank as u64);
        stream.write_all(&[1u8])?;
        stream.write_all(&digest)?;
    } else {
        stream.write_all(&[0u8])?;
    }
    stream.flush()?;
    Ok(())
}

fn recv_handshake(
    stream: &mut TcpStream,
    expected_token: Option<&str>,
) -> Result<usize> {
    let mut rank_bytes = [0u8; 4];
    stream.read_exact(&mut rank_bytes)?;
    let peer_rank = u32::from_le_bytes(rank_bytes) as usize;

    let mut auth_flag = [0u8; 1];
    stream.read_exact(&mut auth_flag)?;
    match (expected_token, auth_flag[0]) {
        (Some(tok), 1u8) => {
            let mut peer_digest = [0u8; 32];
            stream.read_exact(&mut peer_digest)?;
            let expected = compute_auth_digest(tok, peer_rank as u64);
            if !ct_eq_32(&peer_digest, &expected) {
                bail!("TCP cluster authentication failed for peer rank {peer_rank}");
            }
        }
        (Some(_), _) => {
            bail!("TCP cluster authentication required but peer rank {peer_rank} sent no token");
        }
        (None, 1u8) => {
            let mut discard = [0u8; 32];
            stream.read_exact(&mut discard)?;
            bail!("TCP peer rank {peer_rank} requires authentication token, but none configured");
        }
        (None, 0u8) => {}
        (None, other) => {
            bail!("invalid TCP handshake auth flag {other} from peer rank {peer_rank}");
        }
    }
    Ok(peer_rank)
}

impl TcpTransport {
    /// Creates a `TcpTransport` using optional `DARKFOREST_CLUSTER_TOKEN` environment variable.
    pub fn new(
        rank: usize,
        world_size: usize,
        bind_addr: &str,
        bind_port: u16,
        peers: &HashMap<usize, (String, u16)>,
    ) -> Result<Self> {
        let env_token = std::env::var("DARKFOREST_CLUSTER_TOKEN").ok();
        let tok_ref = env_token
            .as_deref()
            .filter(|s| !s.is_empty());
        Self::new_with_token(rank, world_size, bind_addr, bind_port, peers, tok_ref)
    }

    /// Creates a `TcpTransport` with explicit optional shared-secret token authentication.
    pub fn new_with_token(
        rank: usize,
        world_size: usize,
        bind_addr: &str,
        bind_port: u16,
        peers: &HashMap<usize, (String, u16)>,
        auth_token: Option<&str>,
    ) -> Result<Self> {
        if rank >= world_size {
            bail!("invalid rank {rank} for world_size {world_size}");
        }
        let listener = TcpListener::bind(format!("{}:{}", bind_addr, bind_port))?;
        listener.set_nonblocking(false)?;

        let mut connections = HashMap::new();

        // Connect to peers with rank < self.rank
        for (&peer_rank, (peer_ip, peer_port)) in peers {
            if peer_rank < rank {
                let mut stream = TcpStream::connect(format!("{}:{}", peer_ip, peer_port))?;
                stream.set_nodelay(true)?;
                send_handshake(&mut stream, rank, auth_token)?;
                let ack_rank = recv_handshake(&mut stream, auth_token)?;
                if ack_rank != peer_rank {
                    bail!("TCP handshake rank mismatch: expected {peer_rank}, got {ack_rank}");
                }
                connections.insert(peer_rank, stream);
            }
        }

        // Accept incoming connections from peers with rank > self.rank
        for _ in (rank + 1)..world_size {
            let (mut stream, _) = listener.accept()?;
            stream.set_nodelay(true)?;
            let peer_rank = recv_handshake(&mut stream, auth_token)?;
            if peer_rank >= world_size || peer_rank == rank || connections.contains_key(&peer_rank) {
                bail!("invalid or duplicate peer rank {peer_rank} in TCP handshake (self={rank}, world_size={world_size})");
            }
            send_handshake(&mut stream, rank, auth_token)?;
            connections.insert(peer_rank, stream);
        }

        Ok(Self {
            rank,
            world_size,
            connections: Mutex::new(connections),
            _listener: Some(listener),
        })
    }
}

impl Transport for TcpTransport {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn send_to(&self, dest_rank: usize, data: &[f32]) -> Result<()> {
        let mut conns = self.connections.lock().unwrap();
        let stream = conns
            .get_mut(&dest_rank)
            .ok_or_else(|| anyhow::anyhow!("No TCP connection to rank {}", dest_rank))?;

        // Send byte length followed by raw byte payload
        let byte_len_usize = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("TCP frame size overflow"))?;
        if byte_len_usize > MAX_TCP_FRAME_BYTES {
            bail!(
                "TCP frame size {byte_len_usize} exceeds MAX_TCP_FRAME_BYTES ({MAX_TCP_FRAME_BYTES})"
            );
        }
        let byte_len = byte_len_usize as u32;
        stream.write_all(&byte_len.to_le_bytes())?;

        let byte_slice = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * std::mem::size_of::<f32>())
        };
        stream.write_all(byte_slice)?;
        stream.flush()?;
        Ok(())
    }

    fn recv_from(&self, src_rank: usize, expected_len: usize) -> Result<Vec<f32>> {
        let mut conns = self.connections.lock().unwrap();
        let stream = conns
            .get_mut(&src_rank)
            .ok_or_else(|| anyhow::anyhow!("No TCP connection to rank {}", src_rank))?;

        let mut len_bytes = [0u8; 4];
        stream.read_exact(&mut len_bytes)?;
        let byte_len = u32::from_le_bytes(len_bytes) as usize;
        if byte_len > MAX_TCP_FRAME_BYTES {
            bail!(
                "TCP frame header {byte_len} bytes exceeds MAX_TCP_FRAME_BYTES ({MAX_TCP_FRAME_BYTES}); aborting read"
            );
        }

        let expected_bytes = expected_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("expected TCP frame size overflow"))?;
        if byte_len != expected_bytes {
            // Drain socket buffer to prevent persistent framing corruption
            let mut discard = vec![0u8; byte_len.min(65536)];
            let mut remaining = byte_len;
            while remaining > 0 {
                let to_read = remaining.min(discard.len());
                let _ = stream.read_exact(&mut discard[..to_read]);
                remaining -= to_read;
            }
            bail!("TCP byte length mismatch: expected {} bytes, got {}", expected_bytes, byte_len);
        }

        let mut buffer = vec![0.0f32; expected_len];
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(buffer.as_mut_ptr() as *mut u8, expected_bytes)
        };
        stream.read_exact(byte_slice)?;
        Ok(buffer)
    }

    fn barrier(&self) -> Result<()> {
        if self.world_size <= 1 {
            return Ok(());
        }
        let mut conns = self.connections.lock().unwrap();
        if self.rank == 0 {
            // Master coordinates: collect arrival from all worker ranks
            for r in 1..self.world_size {
                if let Some(stream) = conns.get_mut(&r) {
                    let mut token = [0u8; 1];
                    stream.read_exact(&mut token)?;
                }
            }
            // Master releases all worker ranks
            for r in 1..self.world_size {
                if let Some(stream) = conns.get_mut(&r) {
                    stream.write_all(&[1u8])?;
                    stream.flush()?;
                }
            }
        } else {
            // Worker signals arrival to rank 0
            if let Some(stream) = conns.get_mut(&0) {
                stream.write_all(&[1u8])?;
                stream.flush()?;
                // Worker awaits release notification from rank 0
                let mut token = [0u8; 1];
                stream.read_exact(&mut token)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn pick_free_port() -> u16 {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    #[test]
    fn tcp_transport_token_auth_accepts_match_and_rejects_mismatch() {
        let p0 = pick_free_port();
        let p1 = pick_free_port();
        let mut peers = HashMap::new();
        peers.insert(0usize, ("127.0.0.1".to_string(), p0));
        peers.insert(1usize, ("127.0.0.1".to_string(), p1));

        let peers_bg = peers.clone();
        let t0 = thread::spawn(move || {
            TcpTransport::new_with_token(0, 2, "127.0.0.1", p0, &peers_bg, Some("secret-token"))
        });
        thread::sleep(Duration::from_millis(25));
        let t1 =
            TcpTransport::new_with_token(1, 2, "127.0.0.1", p1, &peers, Some("secret-token"))
                .expect("matching token should connect");
        let t0 = t0.join().unwrap().expect("rank 0 should accept matching token");

        t1.send_to(0, &[1.5, -2.5]).unwrap();
        let got = t0.recv_from(1, 2).unwrap();
        assert_eq!(got, vec![1.5, -2.5]);

        // Mismatched token must fail cleanly
        let p0_bad = pick_free_port();
        let p1_bad = pick_free_port();
        let mut peers_bad = HashMap::new();
        peers_bad.insert(0usize, ("127.0.0.1".to_string(), p0_bad));
        peers_bad.insert(1usize, ("127.0.0.1".to_string(), p1_bad));
        let pb_bg = peers_bad.clone();
        let bad0 = thread::spawn(move || {
            TcpTransport::new_with_token(0, 2, "127.0.0.1", p0_bad, &pb_bg, Some("good-token"))
        });
        thread::sleep(Duration::from_millis(25));
        let bad1 =
            TcpTransport::new_with_token(1, 2, "127.0.0.1", p1_bad, &peers_bad, Some("wrong-token"));
        assert!(bad1.is_err());
        assert!(bad0.join().unwrap().is_err());
    }

    #[test]
    fn tcp_transport_rejects_oversized_frame_header() {
        let p0 = pick_free_port();
        let listener = TcpListener::bind(("127.0.0.1", p0)).unwrap();
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = recv_handshake(&mut s, None).unwrap();
            send_handshake(&mut s, 0, None).unwrap();
            // Send 0xFFFFFFFF oversized frame header (DoS simulation)
            s.write_all(&u32::MAX.to_le_bytes()).unwrap();
            s.flush().unwrap();
        });
        thread::sleep(Duration::from_millis(20));
        let mut peers = HashMap::new();
        peers.insert(0usize, ("127.0.0.1".to_string(), p0));
        let t1 = TcpTransport::new_with_token(1, 2, "127.0.0.1", pick_free_port(), &peers, None)
            .unwrap();
        let err = t1.recv_from(0, 4).unwrap_err().to_string();
        assert!(err.contains("MAX_TCP_FRAME_BYTES"), "unexpected err: {err}");
        srv.join().unwrap();
    }
}

