#![cfg(feature="cuda")]
use dsx::gpu::*;
use dsx::topk::{Rows,TopK};
fn timing(g:&Gpu,f:impl Fn())->f32 {
    let (a,b)=(g.timed_event().unwrap(),g.timed_event().unwrap());
    f(); g.record(a,false).unwrap();
    for _ in 0..12 {f();}
    g.record(b,false).unwrap(); g.sync().unwrap(); g.elapsed_ms(a,b).unwrap()*1000./12.
}
#[test]
fn long_decode(){
 let g=Gpu::new(0).unwrap();
 let tk=TopK::new(&g).unwrap();
 let mut seed=std::env::var("BF_SEED").unwrap_or("927".into()).parse::<u64>().unwrap();
 let mut rand=|| {seed^=seed<<13;seed^=seed>>7;seed^=seed<<17; (seed%20001) as f32/10000.-1.};
 let size=262144*128usize;
 let raw=g.upload(&(0..size).map(|_|rand()).collect::<Vec<_>>()).unwrap();
 let k=g.alloc(2*size).unwrap();
 let q=g.upload(&(0..4096).map(|_|rand()).collect::<Vec<_>>()).unwrap();
 for (ptr,n) in [(raw.ptr,size),(q.ptr,4096)] {
   g.launch(g.kernel("fake_fp4").unwrap(),((n/256) as u32,1,1),256,0,&[Arg::P(ptr),Arg::I(n as i32),Arg::I(32),Arg::I(0)]).unwrap();
 }
 g.launch(g.kernel("store_bf16").unwrap(),((size/256) as u32,1,1),256,0,&[Arg::P(raw.ptr),Arg::P(k.ptr),Arg::I(size as i32)]).unwrap();
 for &(n,hide,zero) in &[(8192usize,0usize,false),(16384,0,false),(16385,0,false),(32768,0,false),(32771,11,false),(65536,0,false),(131072,0,false),(131073,0,false),(262144,0,false),(32769,0,true),(131073,6000,true),(262143,262139,true)] {
    let w=g.upload(&(0..32).map(|_|if zero {0.0f32} else {rand()}).collect::<Vec<_>>()).unwrap();
    let vis=g.upload(&[(n-hide) as i32]).unwrap();
    let score=g.alloc(n*4).unwrap();
    let s2=g.alloc(n*4).unwrap();
    let ids=g.alloc(8192).unwrap();
    let mask=g.alloc(n.div_ceil(8)).unwrap();
    let pairs=g.alloc(8*32768).unwrap();
    let pos=g.alloc(2048).unwrap();
    let tmp=g.alloc(4<<20).unwrap();
    let rows=Rows{scores:score.ptr,lds:n,rows:1,ns:0,n_max:n};
    let nb=n.div_ceil(8);
    let read=||g.download::<i32>(pos.ptr,512).unwrap();
    let orig=g.kernel("indexer_score").unwrap();
    let base=||g.launch(orig,(nb as u32,1,1),256,0,&[Arg::P(q.ptr),Arg::P(k.ptr),Arg::P(w.ptr),Arg::P(score.ptr),Arg::P(vis.ptr),Arg::I(n as i32),Arg::I(32),Arg::I(128)]).unwrap();
    let bm=||tk.blocks(&g,&rows,8,2048,mask.ptr,nb,tmp.ptr).unwrap();
    let select=||tk.topk(&g,&rows,512,mask.ptr,nb,8,pos.ptr,512,tmp.ptr).unwrap();
    let compact=||tk.packed_positions(&g,pairs.ptr,pos.ptr).unwrap();
    base();bm();select();let reference=read();
    let expected=g.download::<u32>(score.ptr,n).unwrap();
    let kept:Vec<i32>=g.download::<u8>(mask.ptr,nb).unwrap().into_iter().enumerate().filter_map(|(i,x)| if x>0{Some(i as i32)}else{None}).collect();
    // The original mask has no padding. Paired selection may put -1 at any discarded
    // -inf slot, including before the forced last block. Compare ordered valid IDs.
    let selected_ids=||g.download::<i32>(ids.ptr,2048).unwrap().into_iter().filter(|&i|i != -1).collect::<Vec<_>>();
    let mut results=vec![];
    if hide==0 && !zero {results.push(("base",timing(&g,base)));results.push(("select",timing(&g,select)));results.push(("bm",timing(&g,bm)));}
    for name in ["ix_vec","ix_shared","ix_tc","ix_tc_max","ix_max","ix_vec_max","ix_shared_max","ix_gather","ix_vec_gather","ix_shared_gather"] {
        let gather=name.ends_with("gather");
        let maxima=name.ends_with("max");
        if (gather||maxima) && n<=16384 {continue;}
        let tc=name.starts_with("ix_tc");
        let f=g.kernel(if tc {"ix_tc"}else{name}).unwrap();
        let launch=||g.launch(f,(if gather{2048}else if tc {n.div_ceil(64) as u32}else{nb as u32},1,1),if tc {128}else{256},0,
            &[Arg::P(q.ptr),Arg::P(k.ptr),Arg::P(w.ptr),Arg::P(if gather{pairs.ptr}else{s2.ptr}),Arg::P(vis.ptr),Arg::I(n as i32),Arg::P(ids.ptr),Arg::P(if maxima {pairs.ptr}else{0})]).unwrap();
        if gather {
            tk.kept_ids(&g,&rows,ids.ptr,tmp.ptr,0).unwrap();
            assert_eq!(kept,selected_ids());
        }
        launch();
        if gather {
            compact();
            assert_eq!(reference,read(),"{name} n={n}");
            if name=="ix_gather" && hide==0 && !zero {results.push(("compact",timing(&g,compact)));}
        } else {
            let actual=g.download::<u32>(s2.ptr,n).unwrap();
            let diff=expected.iter().zip(&actual).filter(|(a,b)|a!=b).count();
            if tc {
                tk.topk(&g,&Rows{scores:s2.ptr,..rows},512,mask.ptr,nb,8,pos.ptr,512,tmp.ptr).unwrap();
                let x=read();
                println!("TC {n} {diff} delta_set={}",reference.iter().filter(|j|!x.contains(j)).count());
            } else {assert_eq!(diff,0,"{name} {n}");}
            if maxima {
                tk.kept_ids(&g,&rows,ids.ptr,tmp.ptr,pairs.ptr).unwrap();
                assert_eq!(kept,selected_ids());
            }
        }
        if hide==0 && !zero {results.push((name,timing(&g,launch)));}
    }
    println!("RESULT {n} {hide} {zero} {results:?}");
 }
}
