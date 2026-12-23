//! PM wire protocol shared by server and client.
//! - `proto`: prost-generated messages from `pm.proto`
//! - `transport`: 12B frame header + length-delimited codec + writer loop

pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/kvcache.pm.v1.rs"));
}

pub mod rdma;
pub mod transport;

#[cfg(feature = "otel")]
pub mod otel;
