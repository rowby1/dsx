#![cfg(feature = "cuda")]
//! Run with cargo test --release --features cuda -p dsx --test gpu_verify -- --ignored
use dsx::gpu::{Arg::{F, I, P}, Gpu};
use dsx::handoff::{MAXT, NTOK, ROUTE, SEL, WTS, X};

#[test]
#[ignore = "requires CUDA"]
fn verify_route_matches_separate_publication() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let (e, k, dim) = (384, 6, 5120);
    let x = g.upload(&(0..MAXT * dim).map(|i| i as f32).collect::<Vec<_>>())?;
    // Ties across lanes, non-finite inputs, per-token offsets, and an optional selection bonus.
    let logits = g.upload(&(0..MAXT * e).map(|i| if i % 19 == 0 { f32::NAN } else { (i % 53) as f32 }).collect::<Vec<_>>())?;
    let bias = g.alloc_zeroed(e * 4)?;
    let bonus = g.upload(&(0..e).map(|i| (i % 5) as f32).collect::<Vec<_>>())?;
    for t in 2..=MAXT {
        let bytes = X + t * dim * 4;
        let mut reference = vec![];
        for fuse in [false, true] {
            let out = g.alloc_zeroed(bytes)?;
            let sel = g.alloc_zeroed(t * k * 4)?;
            let wts = g.alloc_zeroed(t * k * 4)?;
            let mut args = vec![P(logits.ptr), P(bias.ptr), P(sel.ptr), P(wts.ptr), I(e as i32),
                                I(k as i32), F(2.5), P(if t % 2 == 0 { bonus.ptr } else { 0 })];
            if fuse {
                args.extend([P(x.ptr), I(dim as i32), P(out.ptr), I(27), I(t as i32)]);
                g.launch(g.kernel("verify_route")?, (1, 1, 1), 256, 0, &args)?;
            } else {
                g.launch(g.kernel("router_topk")?, (t as u32, 1, 1), 32, 0, &args)?;
                g.launch(g.kernel("publish_route")?, (1, 1, 1), 1024, 0,
                    &[P(sel.ptr), P(wts.ptr), I(k as i32), P(x.ptr), I(dim as i32), P(out.ptr), I(27), I(t as i32)])?;
            }
            let words = g.download::<u32>(out.ptr, bytes / 4)?;
            assert_eq!(words[ROUTE / 4], 27);
            assert_eq!(words[NTOK / 4], t as u32);
            for (offset, ptr) in [(SEL, sel.ptr), (WTS, wts.ptr)] {
                assert_eq!(g.download::<u32>(ptr, t*k)?, &words[offset/4..offset/4+t*k]);
            }
            // Skip the handoff timestamp.
            if fuse {
                assert!(reference == words[NTOK/4..], "route payload mismatch at T={t}");
            } else {
                reference.extend_from_slice(&words[NTOK/4..]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn verify_r4_matches_strided_gemv() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let (n, k, ldx, ldy) = (2048usize, 1280usize, 1312usize, 2064usize);
    let q = g.upload(&(0..n*k).map(|i| (i.wrapping_mul(7919) ^ (i >> 8)) as i8).collect::<Vec<_>>())?;
    let d = g.upload(&vec![half::f16::from_f32(0.017); n*k/32])?;
    let x = g.upload(&(0..MAXT*ldx).map(|i| (i % 179) as f32 * 0.013 - 1.0).collect::<Vec<_>>())?;
    for t in 2..=MAXT {
        let a = g.alloc_zeroed(t * ldy * 4)?;
        let b = g.alloc_zeroed(t * ldy * 4)?;
        let grid = ((n / 16) as u32, 1, 1);
        g.launch(g.kernel("gemv_q8r4")?, grid, 128, 0, &[P(q.ptr), P(x.ptr), P(a.ptr), I(n as i32),
            I(k as i32), I(t as i32), I(ldx as i32), I(ldy as i32), P(d.ptr)])?;
        g.launch(g.kernel(&format!("verify_r4_{t}"))?, grid, 128, 0, &[P(q.ptr), P(x.ptr), P(b.ptr),
            I(k as i32), I(ldx as i32), I(ldy as i32), P(d.ptr)])?;
        let a = g.download::<f32>(a.ptr, t * ldy)?;
        let b = g.download::<f32>(b.ptr, t * ldy)?;
        for (i, (u, v)) in a.into_iter().zip(b).enumerate() {
            assert_eq!(u.to_bits(), v.to_bits(), "T={t} index={i}");
        }
    }
    Ok(())
}
