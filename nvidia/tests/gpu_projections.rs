#![cfg(feature="cuda")]
use dsx::gpu::*;
#[test]
fn shapes() {
    let g=Gpu::new(0).unwrap();
    let mut seed=937u64;
    let mut rnd=|| { seed^=seed<<13; seed^=seed>>7; seed^=seed<<17; seed };
    for (tag,n,k) in [("oa",8192usize,4096usize),("ob",5120,8192),("qb",32768,1280)] {
        let w=g.upload(&(0..n*k).map(|_|rnd() as i8).collect::<Vec<_>>()).unwrap();
        let d=g.upload(&(0..n*k/32).map(|_|half::f16::from_f32((1+(rnd()%63)) as f32*0.0003)).collect::<Vec<_>>()).unwrap();
        let x=g.upload(&(0..if tag=="oa"{8*k}else{k}).map(|_|(rnd()%10007) as f32/5003.-1.).collect::<Vec<_>>()).unwrap();
        let y=g.alloc(4*n).unwrap();
        let mut variants=vec![(if tag=="oa"{"gemv_q8g_bf".to_string()}else{"gemv_q8r1".to_string()},128u32)];
        for b in [64,128,256,512] {
            for u in [1,2,4] {
                if tag!="oa" || u==1 { variants.push((format!("qe_{tag}_{b}_{u}"),b)); }
            }
        }
        let mut reference=vec![];
        let t0=g.timed_event().unwrap();
        let t1=g.timed_event().unwrap();
        for round in 0..8 {
            for (name,b) in &variants {
                let f=g.kernel(name).unwrap();
                let mut a=vec![Arg::P(w.ptr),Arg::P(x.ptr),Arg::P(y.ptr)];
                if !name.starts_with("qe_") {
                    a.extend([Arg::I(n as i32),Arg::I(k as i32)]);
                    if tag=="oa" {a.extend([Arg::I(1024),Arg::I(k as i32)]);}
                    else {a.extend([Arg::I(1),Arg::I(k as i32),Arg::I(n as i32)]);}
                }
                a.push(Arg::P(d.ptr));
                let launch=|| g.launch(f,(n as u32/(*b/32),1,1),*b,0,&a).unwrap();
                launch();
                if round==0 {
                    let v:Vec<f32>=g.download(y.ptr,n).unwrap();
                    assert!(v.iter().all(|v|v.is_finite()));
                    if reference.is_empty() {reference=v.clone();}
                    let diff=v.iter().zip(&reference).filter(|(a,b)|a.to_bits()!=b.to_bits()).count();
                    println!("CHECK {tag} {name} {diff}");
                }
                g.record(t0,false).unwrap();
                for _ in 0..80 { launch(); }
                g.record(t1,false).unwrap();g.sync().unwrap();
                if round>0 { println!("TIME {tag} {name} {:.4}",g.elapsed_ms(t0,t1).unwrap()*1000./80.); }
            }
            variants.reverse();
        }
    }
}
