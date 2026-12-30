OPENQASM 3.0;
include "stdgates.inc";
defcalgrammar "openpulse";

// Dark Forest v1.3.0 DemPhysicsBridge TLS-decoupling pulse
// dt=1.5000 ns, slices=16, full_scale=1.434480 rad/ns
cal {
    frame d0 = newframe(d0_port, 0.050000ghz, 0.0);
    array[complex[float[64]], 16] wf_x_tls = {
        -0.566087-0.097245im, -0.129010-0.032291im, 0.248749+0.012739im, 0.535356+0.018354im,
        0.678660-0.004160im, 0.845388-0.039877im, 0.962397-0.067707im, 1.000000-0.037430im,
        1.000000+0.037354im, 0.962396+0.067682im, 0.845384+0.039875im, 0.678654+0.004168im,
        0.535347-0.018343im, 0.248739-0.012729im, -0.129020+0.032299im, -0.566092+0.097248im
    };
}

defcal df_x_tls $q0 {
    play(d0, wf_x_tls);
}

qubit[1] q;
bit[1] c;

// Echoed dynamical-decoupling TLS suppression probe
df_x_tls q[0];
delay[24.00ns] q[0];
df_x_tls q[0];
c[0] = measure q[0];
