#![cfg(all(target_os = "linux", feature = "rdma-ibverbs", not(feature = "rdma")))]

use bytes::Bytes;
use pm_proto::rdma::{
    accept_rdma_channel, connect_rdma_channel, PmRdmaContext, RdmaConfig, RdmaUdReactorPool,
    RDMA_HANDSHAKE_LEN, RDMA_RAFT_SLOT_SIZE, RDMA_UD_HANDSHAKE_LEN,
};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

fn context() -> std::sync::Arc<PmRdmaContext> {
    PmRdmaContext::open(
        &RdmaConfig {
            dev: std::env::var("PM_RDMA_DEV").ok(),
            gid_idx: std::env::var("PM_RDMA_GID_IDX").unwrap().parse().unwrap(),
            poll_us: 50,
            ..Default::default()
        },
        "",
    )
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an active RDMA device and a routable GID"]
async fn rc_idle_credit_and_fragmentation() {
    let ctx = context();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let ctx_s = ctx.clone();
    let server = tokio::spawn(async move {
        let mut stream = listener.accept().await.unwrap().0;
        let mut hs = [0; RDMA_HANDSHAKE_LEN];
        stream.read_exact(&mut hs).await.unwrap();
        accept_rdma_channel(
            ctx_s,
            stream.into_std().unwrap(),
            hs,
            23,
            RDMA_RAFT_SLOT_SIZE,
            "test-rc-server",
            move |frame, _| tx.send(frame).unwrap(),
            || {},
        )
        .await
        .unwrap()
    });
    let (closed, mut closed_rx) = mpsc::unbounded_channel();
    let client = connect_rdma_channel(
        ctx,
        addr.to_string(),
        Duration::from_secs(3),
        42,
        RDMA_RAFT_SLOT_SIZE,
        "test-rc-client",
        |_, _| {},
        move || {
            let _ = closed.send(());
        },
    )
    .await
    .unwrap();
    let server = server.await.unwrap();
    // No data replies: progress requires stand-alone credit returns.
    for len in [1, 244, 245, 32756, 32757, 131072] {
        tokio::time::sleep(Duration::from_millis(80)).await;
        for i in 0..260 {
            client.send(Bytes::from(vec![i as u8; len])).unwrap();
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            for i in 0..260 {
                let frame = rx.recv().await.unwrap();
                assert_eq!(frame.len(), len);
                assert!(frame.iter().all(|&b| b == i as u8));
            }
        })
        .await
        .unwrap();
    }
    server.close();
    tokio::time::timeout(Duration::from_secs(2), closed_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(!client.is_alive());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an active RDMA device and a routable GID"]
async fn ud_shared_qp_repost_and_peer_close() {
    let ctx = context();
    let servers = RdmaUdReactorPool::new(ctx.clone(), 1, 4096, 2048, 0, "test-ud-s").unwrap();
    let clients = RdmaUdReactorPool::new(ctx, 1, 4096, 2048, 0, "test-ud-c").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (closed, mut closed_rx) = mpsc::unbounded_channel();
    let mut pairs = Vec::new();
    for id in 0..2u8 {
        let tx = tx.clone();
        let closed = closed.clone();
        let accept = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut hs = [0; RDMA_UD_HANDSHAKE_LEN];
            stream.read_exact(&mut hs).await.unwrap();
            servers
                .accept(
                    stream.into_std().unwrap(),
                    hs,
                    move |frame, _| tx.send((id, frame)).unwrap(),
                    || {},
                )
                .await
                .unwrap()
        };
        let connect = clients.connect(
            addr.to_string(),
            Duration::from_secs(3),
            |_, _| {},
            move || {
                let _ = closed.send(id);
            },
        );
        let (server, client) = tokio::join!(accept, connect);
        pairs.push((server, client.unwrap()));
    }

    // Mix inline, registered and fragmented payloads across two peers. Limit
    // each burst below RQ capacity, but cycle both rings repeatedly in total.
    tokio::time::sleep(Duration::from_millis(80)).await;
    for round in 0..20u8 {
        let mut expected = std::collections::HashSet::new();
        for seq in 0..80u8 {
            for (id, (_, client)) in pairs.iter().enumerate() {
                let len = [240, 241, 1008, 1009, 4097][seq as usize % 5];
                let mut data = vec![seq; len];
                data[..2].copy_from_slice(&[round, id as u8]);
                let frame = Bytes::from(data);
                expected.insert((id as u8, frame.clone()));
                client.send(frame).unwrap();
            }
        }
        tokio::time::timeout(Duration::from_secs(3), async {
            while !expected.is_empty() {
                assert!(expected.remove(&rx.recv().await.unwrap()));
            }
        })
        .await
        .unwrap();
    }
    pairs[0].0.close();
    let closed_id = tokio::time::timeout(Duration::from_secs(2), closed_rx.recv())
        .await
        .unwrap();
    assert_eq!(closed_id, Some(0));
    assert!(!pairs[0].1.is_alive());
    let marker = Bytes::from_static(b"remaining peer");
    pairs[1].1.send(marker.clone()).unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap();
    assert_eq!(got, Some((1, marker)));
}
