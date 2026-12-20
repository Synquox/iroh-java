use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::anyhow;
use crossbeam_channel::Receiver as MpscReceiver;
use crossbeam_channel::Sender as MpscSender;
use crossbeam_channel::unbounded as mpsc_channel;
use iroh::Endpoint;
use iroh::EndpointAddr;
use iroh::RelayMode;
use iroh::Watcher;
use iroh::endpoint::Connection;
use iroh::endpoint::RecvStream;
use iroh::endpoint::SendStream;
use iroh::endpoint::VarInt;
use iroh::endpoint::presets;
use iroh_tickets::endpoint::EndpointTicket;
use jni::objects::JByteBuffer;
use jni::objects::JString;
use jni::sys::jint;
use jni::sys::jlong;
use jni::sys::jsize;
use tokio::runtime::Runtime;

use iroh_java_proc_macros::export;
use jni::objects::JByteArray;
use jni::objects::JObjectArray;
use jni::objects::JValue;
use jni::{
    JNIEnv,
    objects::{GlobalRef, JClass, JObject},
};
use tokio::sync::Mutex;
use zerocopy::IntoBytes;

trait JavaWrapped: Sized {
    unsafe fn write_to_jobject<'other_local>(
        self,
        env: &mut JNIEnv<'_>,
        object: impl AsRef<JObject<'other_local>>,
    ) -> jni::errors::Result<()>;

    unsafe fn get_from_jobject<'a, 'local, 'other_local>(
        env: &'a mut JNIEnv<'local>,
        object: impl AsRef<JObject<'other_local>>,
    ) -> jni::errors::Result<std::sync::MutexGuard<'a, Self>>;

    unsafe fn take_from_jobject<'other_local>(
        env: &mut JNIEnv<'_>,
        object: impl AsRef<JObject<'other_local>>,
    ) -> jni::errors::Result<Self>;
}

macro_rules! impl_java_wrapped {
    ($type:ty, $field_name:literal) => {
        impl JavaWrapped for $type {
            unsafe fn write_to_jobject<'other_local>(
                self,
                env: &mut JNIEnv<'_>,
                object: impl AsRef<JObject<'other_local>>,
            ) -> jni::errors::Result<()> {
                unsafe { env.set_rust_field(object, $field_name, self) }
            }

            unsafe fn get_from_jobject<'a, 'local, 'other_local>(
                env: &'a mut JNIEnv<'local>,
                object: impl AsRef<JObject<'other_local>>,
            ) -> jni::errors::Result<std::sync::MutexGuard<'a, Self>> {
                unsafe { env.get_rust_field(object, $field_name) }
            }

            unsafe fn take_from_jobject<'other_local>(
                env: &mut JNIEnv<'_>,
                object: impl AsRef<JObject<'other_local>>,
            ) -> jni::errors::Result<Self> {
                unsafe { env.take_rust_field(object, $field_name) }
            }
        }
    };
}

type DeferredInitializer =
    Box<dyn for<'local> FnOnce(&mut JNIEnv<'local>) -> anyhow::Result<JObject<'local>> + Send>;

impl_java_wrapped!(DeferredInitializer, "ptrDeferredObjectMaker");

#[export(Java_link_e4mc_iroh_Native_resolveDeferredInitializer)]
fn resolve_deferred_initializer<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    deferred: JObject<'local>,
) -> anyhow::Result<JObject<'local>> {
    let deferred: DeferredInitializer =
        unsafe { DeferredInitializer::take_from_jobject(env, deferred)? };
    deferred(env)
}

struct CallbackResult {
    handle: GlobalRef,
    object: anyhow::Result<DeferredInitializer>,
    cleanup: Option<Box<dyn FnOnce() + Send>>,
}

#[derive(Clone)]
struct EndpointBundle {
    runtime: Arc<Runtime>,
    endpoint: Endpoint,
    sender: MpscSender<Option<CallbackResult>>,
    cached_reflexive: Option<SocketAddr>,
}

struct CallbackHandle {
    future: GlobalRef,
    sender: MpscSender<Option<CallbackResult>>,
}

impl CallbackHandle {
    fn resolve(
        self,
        object: impl for<'local> FnOnce(&mut JNIEnv<'local>) -> anyhow::Result<JObject<'local>>
        + Send
        + 'static,
    ) {
        _ = self.sender.send(Some(CallbackResult {
            handle: self.future,
            object: Ok(Box::new(object)),
            cleanup: None,
        }));
    }

    fn resolve_multi(
        &mut self,
        object: impl for<'local> FnOnce(&mut JNIEnv<'local>) -> anyhow::Result<JObject<'local>>
        + Send
        + 'static,
    ) {
        _ = self.sender.send(Some(CallbackResult {
            handle: self.future.clone(),
            object: Ok(Box::new(object)),
            cleanup: None,
        }));
    }

    fn reject(self, error: impl Into<anyhow::Error>) {
        _ = self.sender.send(Some(CallbackResult {
            handle: self.future,
            object: Err(error.into()),
            cleanup: None,
        }));
    }

    fn reject_with_cleanup(
        self,
        error: impl Into<anyhow::Error>,
        cleanup: impl FnOnce() + Send + 'static,
    ) {
        _ = self.sender.send(Some(CallbackResult {
            handle: self.future,
            object: Err(error.into()),
            cleanup: Some(Box::new(cleanup)),
        }));
    }
}

impl_java_wrapped!(EndpointBundle, "ptrEndpointBundle");

fn retain_direct_addrs(addr: &mut EndpointAddr) {
    addr.addrs.retain(|transport| transport.is_ip());
}

fn direct_ticket(addr: &mut EndpointAddr) -> String {
    retain_direct_addrs(addr);
    EndpointTicket::new(addr.clone()).to_string()
}

fn stun_probe_servers(stun_servers: &[String], timeout: Duration) -> Option<(u16, SocketAddr)> {
    let sock = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)).ok()?;
    let local_port = sock.local_addr().ok()?.port();
    let _ = sock.set_read_timeout(Some(timeout));
    let _ = sock.set_write_timeout(Some(timeout));

    let tx_id: [u8; 12] = {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let bytes = nanos.to_be_bytes();
        let mut id = [0u8; 12];
        id.copy_from_slice(&bytes[4..16]);
        id
    };

    let mut req = [0u8; 20];
    req[0..2].copy_from_slice(&0x0001u16.to_be_bytes());
    req[2..4].copy_from_slice(&0u16.to_be_bytes());
    req[4..8].copy_from_slice(&0x2112A442u32.to_be_bytes());
    req[8..20].copy_from_slice(&tx_id);

    let mut buf = [0u8; 512];
    for server in stun_servers {
        let Ok(mut addrs) = server.to_socket_addrs() else {
            continue;
        };
        let Some(target) = addrs.find(|a| a.is_ipv4()) else {
            continue;
        };
        if sock.send_to(&req, target).is_err() {
            continue;
        }
        if let Ok((len, _)) = sock.recv_from(&mut buf) {
            if let Some(reflexive) = parse_stun_binding_response(&buf[..len], &tx_id) {
                return Some((local_port, reflexive));
            }
        }
    }
    None
}

fn parse_stun_binding_response(data: &[u8], tx_id: &[u8; 12]) -> Option<SocketAddr> {
    if data.len() < 20 {
        return None;
    }
    let msg_type = u16::from_be_bytes([data[0], data[1]]);
    let msg_len = u16::from_be_bytes([data[2], data[3]]) as usize;
    let cookie = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    if msg_type != 0x0101 || cookie != 0x2112A442 || &data[8..20] != tx_id {
        return None;
    }
    let end = (20 + msg_len).min(data.len());
    let mut offset = 20usize;
    let mut fallback_mapped: Option<SocketAddr> = None;
    while offset + 4 <= end {
        let attr_type = u16::from_be_bytes([data[offset], data[offset + 1]]);
        let attr_len = u16::from_be_bytes([data[offset + 2], data[offset + 3]]) as usize;
        offset += 4;
        if offset + attr_len > end {
            break;
        }
        let val = &data[offset..offset + attr_len];
        if attr_type == 0x0020 && val.len() >= 8 {
            let family = val[1];
            let xport = u16::from_be_bytes([val[2], val[3]]) ^ 0x2112;
            if family == 0x01 && val.len() >= 8 {
                let cookie_b = 0x2112A442u32.to_be_bytes();
                let ip = Ipv4Addr::new(
                    val[4] ^ cookie_b[0],
                    val[5] ^ cookie_b[1],
                    val[6] ^ cookie_b[2],
                    val[7] ^ cookie_b[3],
                );
                return Some(SocketAddr::new(IpAddr::V4(ip), xport));
            } else if family == 0x02 && val.len() >= 20 {
                let mut mask = [0u8; 16];
                mask[0..4].copy_from_slice(&0x2112A442u32.to_be_bytes());
                mask[4..16].copy_from_slice(tx_id);
                let mut ip_b = [0u8; 16];
                for i in 0..16 {
                    ip_b[i] = val[4 + i] ^ mask[i];
                }
                return Some(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(ip_b)), xport));
            }
        } else if attr_type == 0x0001 && val.len() >= 8 && val[1] == 0x01 {
            let port = u16::from_be_bytes([val[2], val[3]]);
            let ip = Ipv4Addr::new(val[4], val[5], val[6], val[7]);
            fallback_mapped = Some(SocketAddr::new(IpAddr::V4(ip), port));
        }
        offset += (attr_len + 3) & !3;
    }
    fallback_mapped
}

fn read_jstring_vec<'local>(
    env: &mut JNIEnv<'local>,
    arr: &JObjectArray<'local>,
) -> anyhow::Result<Vec<String>> {
    let len = env.get_array_length(arr)?;
    let mut out = Vec::with_capacity(len as usize);
    for i in 0..len {
        let obj = env.get_object_array_element(arr, i)?;
        if obj.is_null() {
            continue;
        }
        let s: String = env.get_string(&JString::from(obj))?.into();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    Ok(out)
}

type CallbackReceiver = MpscReceiver<Option<CallbackResult>>;

impl_java_wrapped!(CallbackReceiver, "ptrCallbackReceiver");

#[export(Java_link_e4mc_iroh_Native_initEndpointBundle)]
fn init_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    alpns: JObjectArray<'local>,
    relays: JObjectArray<'local>,
) -> anyhow::Result<()> {
    let alpns_len = env.get_array_length(&alpns)?;
    let mut alpns_vec = Vec::with_capacity(alpns_len as usize);
    for i in 0..alpns_len {
        let entry = env.get_object_array_element(&alpns, i)?;
        alpns_vec.push(env.convert_byte_array(JByteArray::from(entry))?);
    }
    let _ = relays;
    let runtime = Arc::new(tokio::runtime::Runtime::new()?);
    let default_stun = vec![
        "stun.cloudflare.com:3478".to_string(),
        "stun.l.google.com:19302".to_string(),
    ];
    let probed = stun_probe_servers(&default_stun, Duration::from_millis(800));
    let mut cached_reflexive: Option<SocketAddr> = None;
    let endpoint = if let Some((local_port, reflexive)) = probed {
        let bind_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), local_port);
        match runtime.block_on(
            Endpoint::builder(presets::Minimal)
                .relay_mode(RelayMode::Disabled)
                .clear_address_lookup()
                .bind_addr(bind_v4)?
                .alpns(alpns_vec.clone())
                .bind(),
        ) {
            Ok(ep) => {
                cached_reflexive = Some(reflexive);
                ep
            }
            Err(_) => runtime.block_on(
                Endpoint::builder(presets::Minimal)
                    .relay_mode(RelayMode::Disabled)
                    .clear_address_lookup()
                    .alpns(alpns_vec)
                    .bind(),
            )?,
        }
    } else {
        runtime.block_on(
            Endpoint::builder(presets::Minimal)
                .relay_mode(RelayMode::Disabled)
                .clear_address_lookup()
                .alpns(alpns_vec)
                .bind(),
        )?
    };
    let (sender, receiver) = mpsc_channel();
    let bundle_struct = EndpointBundle {
        runtime,
        endpoint,
        sender,
        cached_reflexive,
    };
    unsafe {
        bundle_struct.write_to_jobject(env, &bundle)?;
        receiver.write_to_jobject(env, &bundle)?;
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_freeEndpointBundle)]
fn free_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
) -> anyhow::Result<()> {
    unsafe {
        let bundle_struct = EndpointBundle::take_from_jobject(env, &bundle)?;
        _ = bundle_struct.sender.send(None);
        bundle_struct
            .runtime
            .block_on(bundle_struct.endpoint.close());
        drop(bundle_struct);
        drop(CallbackReceiver::take_from_jobject(env, &bundle)?);
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_pollEndpointBundle)]
fn poll_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
) -> anyhow::Result<JObject<'local>> {
    let receiver = unsafe { CallbackReceiver::get_from_jobject(env, &bundle)? };
    let polled = receiver.recv()?;
    drop(receiver);
    let Some(polled) = polled else {
        return Err(anyhow!("shutting down"));
    };
    if let Some(cleanup) = polled.cleanup {
        cleanup();
    }
    let handle = env.new_local_ref(polled.handle)?;
    Ok(match polled.object {
        Ok(maker) => {
            let deferred = env.new_object("link/e4mc/iroh/DeferredInitializer", "()V", &[])?;
            unsafe {
                maker.write_to_jobject(env, &deferred)?;
            }
            env.new_object(
                "link/e4mc/iroh/CallbackResolve",
                "(Llink/e4mc/iroh/Resolvable;Llink/e4mc/iroh/DeferredInitializer;)V",
                &[JValue::Object(&handle), JValue::Object(&deferred)],
            )?
        }
        Err(e) => {
            let cause = env.new_string(e.to_string())?;
            let exc = env.new_object(
                "link/e4mc/iroh/NativeException",
                "(Ljava/lang/String;)V",
                &[JValue::Object(&cause)],
            )?;
            env.new_object(
                "link/e4mc/iroh/CallbackReject",
                "(Llink/e4mc/iroh/Resolvable;Ljava/lang/Throwable;)V",
                &[JValue::Object(&handle), JValue::Object(&exc)],
            )?
        }
    })
}

#[export(Java_link_e4mc_iroh_Native_addrEndpointBundle)]
fn addr_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
) -> anyhow::Result<JString<'local>> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? };
    let mut addr = bundle.endpoint.addr();
    drop(bundle);
    let ticket = direct_ticket(&mut addr);
    Ok(env.new_string(ticket)?)
}

#[export(Java_link_e4mc_iroh_Native_watchAddrEndpointBundle)]
fn watch_addr_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let mut handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender,
    };
    bundle.runtime.spawn(async move {
        let mut watch = bundle.endpoint.watch_addr();
        while let Ok(mut addr) = watch.updated().await {
            retain_direct_addrs(&mut addr);
            if addr.addrs.is_empty() {
                continue;
            }
            let ticket = direct_ticket(&mut addr);
            handle.resolve_multi(move |env| Ok(env.new_string(ticket)?.into()));
        }
        handle.resolve(|_| Ok(JObject::null()));
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_onlineEndpointBundle)]
fn online_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender,
    };
    bundle.runtime.spawn(async move {
        let mut addr = bundle.endpoint.addr();
        let ticket = direct_ticket(&mut addr);
        handle.resolve(move |env| Ok(env.new_string(ticket)?.into()));
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_closeEndpointBundle)]
fn close_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender,
    };
    bundle.runtime.spawn(async move {
        bundle.endpoint.close().await;
        handle.resolve(|_| Ok(JObject::null()));
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_acceptEndpointBundle)]
fn accept_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    prefuture: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let prehandle = CallbackHandle {
        future: env.new_global_ref(prefuture)?,
        sender: bundle.sender.clone(),
    };
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender.clone(),
    };
    bundle.runtime.clone().spawn(async move {
        match bundle.endpoint.accept().await {
            Some(conn) => {
                prehandle.resolve(|_| Ok(JObject::null()));
                match match conn.accept() {
                    Ok(conn) => conn.await,
                    Err(e) => Err(e.into()),
                } {
                    Ok(conn) => {
                        let conn = IrohConnection {
                            runtime: bundle.runtime,
                            connection: conn,
                            sender: bundle.sender,
                        };
                        handle.resolve(|env| {
                            let obj = env.new_object("link/e4mc/iroh/Connection", "()V", &[])?;
                            unsafe {
                                conn.write_to_jobject(env, &obj)?;
                            }
                            Ok(obj)
                        });
                    }
                    Err(e) => {
                        handle.reject(e);
                    }
                }
            }
            None => {
                prehandle.resolve(|_| Ok(JObject::null()));
                handle.resolve(|_| Ok(JObject::null()));
            }
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_connectEndpointBundle)]
fn connect_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    addr: JString<'local>,
    alpn: JByteArray<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender.clone(),
    };
    let alpn = env.convert_byte_array(alpn)?;
    let addr: String = env.get_string(&addr)?.into();
    let mut addr: EndpointAddr = EndpointTicket::from_str(&addr)?.into();
    retain_direct_addrs(&mut addr);
    if addr.addrs.is_empty() {
        handle.reject(anyhow!(
            "share code has no direct IP addresses; direct connection is impossible. Ask the host to check IPv6, UPnP/NAT-PMP/PCP, or port forwarding"
        ));
        return Ok(());
    }
    bundle.runtime.clone().spawn(async move {
        match bundle.endpoint.connect(addr, &alpn).await {
            Ok(conn) => {
                let conn = IrohConnection {
                    runtime: bundle.runtime,
                    connection: conn,
                    sender: bundle.sender,
                };
                handle.resolve(|env| {
                    let obj = env.new_object("link/e4mc/iroh/Connection", "()V", &[])?;
                    unsafe {
                        conn.write_to_jobject(env, &obj)?;
                    }
                    Ok(obj)
                })
            }
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_localPortEndpointBundle)]
fn local_port_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
) -> anyhow::Result<jint> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? };
    let sockets = bundle.endpoint.bound_sockets();
    let port = sockets
        .iter()
        .find(|s| s.is_ipv4())
        .or_else(|| sockets.first())
        .map(|s| s.port() as jint)
        .unwrap_or(-1);
    Ok(port)
}

#[export(Java_link_e4mc_iroh_Native_discoverReflexiveEndpointBundle)]
fn discover_reflexive_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    stun_servers: JObjectArray<'local>,
    timeout_ms: jint,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender.clone(),
    };
    let servers = read_jstring_vec(env, &stun_servers)?;
    let cached = bundle.cached_reflexive;
    let timeout = Duration::from_millis(timeout_ms.max(200).min(10_000) as u64);
    bundle.runtime.spawn_blocking(move || {
        let resolved = cached.or_else(|| stun_probe_servers(&servers, timeout).map(|(_, r)| r));
        match resolved {
            Some(addr) => {
                let s = addr.to_string();
                handle.resolve(move |env| Ok(env.new_string(s)?.into()));
            }
            None => {
                handle.resolve(|_| Ok(JObject::null()));
            }
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_punchPeersEndpointBundle)]
fn punch_peers_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    peer_addrs: JObjectArray<'local>,
    punch_at_epoch_ms: jlong,
    duration_ms: jint,
    interval_ms: jint,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender.clone(),
    };
    let raw_addrs = read_jstring_vec(env, &peer_addrs)?;
    let parsed_addrs: Vec<SocketAddr> = raw_addrs
        .into_iter()
        .filter_map(|s| s.parse::<SocketAddr>().ok())
        .collect();
    let duration = Duration::from_millis(duration_ms.max(200).min(10_000) as u64);
    let interval = Duration::from_millis(interval_ms.max(20).min(1000) as u64);
    let target_ms = punch_at_epoch_ms.max(0) as u128;
    let rt = bundle.runtime.clone();
    bundle.runtime.spawn_blocking(move || {
        if parsed_addrs.is_empty() {
            handle.resolve(|env| {
                let obj = env.new_object("java/lang/Integer", "(I)V", &[JValue::Int(0)])?;
                Ok(obj)
            });
            return;
        }
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        if target_ms > now_ms {
            let wait_ms = (target_ms - now_ms).min(2000) as u64;
            if wait_ms > 0 {
                std::thread::sleep(Duration::from_millis(wait_ms));
            }
        }
        let start = std::time::Instant::now();
        let dummy_key = iroh::SecretKey::from_bytes(&[0u8; 32]).public();
        let mut sent: i32 = 0;
        while start.elapsed() < duration {
            for peer_sa in &parsed_addrs {
                let punch_addr = EndpointAddr::new(dummy_key).with_ip_addr(*peer_sa);
                let ep = bundle.endpoint.clone();
                rt.spawn(async move {
                    let _ = ep.connect(punch_addr, b"e4all-punch").await;
                });
                sent = sent.saturating_add(1);
            }
            std::thread::sleep(interval);
        }
        handle.resolve(move |env| {
            let obj = env.new_object("java/lang/Integer", "(I)V", &[JValue::Int(sent)])?;
            Ok(obj)
        });
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_connectWithCandidatesEndpointBundle)]
fn connect_with_candidates_endpoint_bundle<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    bundle: JObject<'local>,
    addr: JString<'local>,
    peer_addrs: JObjectArray<'local>,
    alpn: JByteArray<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let bundle = unsafe { EndpointBundle::get_from_jobject(env, &bundle)? }.clone();
    let handle = CallbackHandle {
        future: env.new_global_ref(future)?,
        sender: bundle.sender.clone(),
    };
    let alpn = env.convert_byte_array(alpn)?;
    let addr: String = env.get_string(&addr)?.into();
    let mut addr: EndpointAddr = EndpointTicket::from_str(&addr)?.into();
    for raw in read_jstring_vec(env, &peer_addrs)? {
        if let Ok(sa) = raw.parse::<SocketAddr>() {
            addr.addrs.insert(iroh::TransportAddr::Ip(sa));
        }
    }
    retain_direct_addrs(&mut addr);
    if addr.addrs.is_empty() {
        handle.reject(anyhow!(
            "share code has no direct IP addresses; direct connection is impossible. Ask the host to check IPv6, UPnP/NAT-PMP/PCP, or port forwarding"
        ));
        return Ok(());
    }
    bundle.runtime.clone().spawn(async move {
        match bundle.endpoint.connect(addr, &alpn).await {
            Ok(conn) => {
                let conn = IrohConnection {
                    runtime: bundle.runtime,
                    connection: conn,
                    sender: bundle.sender,
                };
                handle.resolve(|env| {
                    let obj = env.new_object("link/e4mc/iroh/Connection", "()V", &[])?;
                    unsafe {
                        conn.write_to_jobject(env, &obj)?;
                    }
                    Ok(obj)
                })
            }
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[derive(Clone)]
struct IrohConnection {
    runtime: Arc<Runtime>,
    connection: Connection,
    sender: MpscSender<Option<CallbackResult>>,
}

impl_java_wrapped!(IrohConnection, "ptrIrohConnection");

#[export(Java_link_e4mc_iroh_Native_closeIrohConnection)]
fn close_iroh_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    code: jlong,
    reason: JByteArray<'local>,
) -> anyhow::Result<()> {
    let code = VarInt::from_u64(code as u64)?;
    let reason = env.convert_byte_array(reason)?;
    let connection = unsafe { IrohConnection::take_from_jobject(env, &connection)? };
    connection.connection.close(code, &reason);
    drop(connection);
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_addrIrohConnection)]
fn addr_iroh_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
) -> anyhow::Result<JString<'local>> {
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? };
    let ticket: EndpointAddr = connection.connection.remote_id().into();
    let ticket = EndpointTicket::new(ticket);
    drop(connection);
    Ok(env.new_string(ticket.to_string())?)
}

#[export(Java_link_e4mc_iroh_Native_exportKeyingMaterialIrohConnection)]
fn export_keying_material_iroh_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    label: JByteArray<'local>,
    context: JByteArray<'local>,
    length: jint,
) -> anyhow::Result<JByteArray<'local>> {
    let label = env.convert_byte_array(label)?;
    let context = env.convert_byte_array(context)?;
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? };
    let mut km = vec![0u8; length as usize];
    connection
        .connection
        .export_keying_material(&mut km, &label, &context)
        .map_err(|_| anyhow!("requested length too long"))?;
    drop(connection);
    Ok(env.byte_array_from_slice(&km)?)
}

#[export(Java_link_e4mc_iroh_Native_acceptBiIrohConnection)]
fn accept_bi_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? }.clone();
    let handle = CallbackHandle {
        future,
        sender: connection.sender.clone(),
    };
    connection.runtime.clone().spawn(async move {
        match connection.connection.accept_bi().await {
            Ok((send, recv)) => handle.resolve(|env| {
                let obj = env.new_object("link/e4mc/iroh/Stream", "()V", &[])?;
                let stream = IrohStream {
                    send: Some(Arc::new(Mutex::new(send))),
                    recv: Some(Arc::new(Mutex::new(recv))),
                    runtime: connection.runtime,
                    sender: connection.sender,
                };
                unsafe {
                    stream.write_to_jobject(env, &obj)?;
                }
                Ok(obj)
            }),
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_acceptUniIrohConnection)]
fn accept_uni_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? }.clone();
    let handle = CallbackHandle {
        future,
        sender: connection.sender.clone(),
    };
    connection.runtime.clone().spawn(async move {
        match connection.connection.accept_uni().await {
            Ok(recv) => handle.resolve(|env| {
                let obj = env.new_object("link/e4mc/iroh/Stream", "()V", &[])?;
                let stream = IrohStream {
                    send: None,
                    recv: Some(Arc::new(Mutex::new(recv))),
                    runtime: connection.runtime,
                    sender: connection.sender,
                };
                unsafe {
                    stream.write_to_jobject(env, &obj)?;
                }
                Ok(obj)
            }),
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_openBiIrohConnection)]
fn open_bi_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? }.clone();
    let handle = CallbackHandle {
        future,
        sender: connection.sender.clone(),
    };
    connection.runtime.clone().spawn(async move {
        match connection.connection.open_bi().await {
            Ok((send, recv)) => handle.resolve(|env| {
                let obj = env.new_object("link/e4mc/iroh/Stream", "()V", &[])?;
                let stream = IrohStream {
                    send: Some(Arc::new(Mutex::new(send))),
                    recv: Some(Arc::new(Mutex::new(recv))),
                    runtime: connection.runtime,
                    sender: connection.sender,
                };
                unsafe {
                    stream.write_to_jobject(env, &obj)?;
                }
                Ok(obj)
            }),
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_openUniIrohConnection)]
fn open_uni_connection<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? }.clone();
    let handle = CallbackHandle {
        future,
        sender: connection.sender.clone(),
    };
    connection.runtime.clone().spawn(async move {
        match connection.connection.open_uni().await {
            Ok(send) => handle.resolve(|env| {
                let obj = env.new_object("link/e4mc/iroh/Stream", "()V", &[])?;
                let stream = IrohStream {
                    send: Some(Arc::new(Mutex::new(send))),
                    recv: None,
                    runtime: connection.runtime,
                    sender: connection.sender,
                };
                unsafe {
                    stream.write_to_jobject(env, &obj)?;
                }
                Ok(obj)
            }),
            Err(e) => handle.reject(e),
        }
    });
    Ok(())
}

#[derive(Clone)]
struct IrohStream {
    send: Option<Arc<Mutex<SendStream>>>,
    recv: Option<Arc<Mutex<RecvStream>>>,
    runtime: Arc<Runtime>,
    sender: MpscSender<Option<CallbackResult>>,
}

impl_java_wrapped!(IrohStream, "ptrIrohStream");

struct MutU8ButSend(*mut u8);

unsafe impl Send for MutU8ButSend {}

#[export(Java_link_e4mc_iroh_Native_freeIrohStream)]
fn free_iroh_stream<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    stream: JObject<'local>,
) -> anyhow::Result<()> {
    let stream = unsafe { IrohStream::take_from_jobject(env, stream)? };
    drop(stream);
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_readIrohStreamByteBuffer)]
fn read_iroh_stream_bytebuffer<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    stream: JObject<'local>,
    buffer: JByteBuffer<'local>,
    offset: jlong,
    maxlen: jlong,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let persist = env.new_global_ref(&buffer)?;
    let addr = MutU8ButSend(env.get_direct_buffer_address(&buffer)?);
    let len = env.get_direct_buffer_capacity(&buffer)?;
    if len < (offset as usize) {
        return Err(anyhow!(
            "ByteBuffer too small! Requested offset is {offset}, but it's only {len} long!"
        ));
    }
    let maxlen = (len - offset as usize).min(maxlen as usize);
    let future = env.new_global_ref(future)?;
    let stream = unsafe { IrohStream::get_from_jobject(env, stream)? };
    let handle = CallbackHandle {
        future,
        sender: stream.sender.clone(),
    };
    if let Some(recv) = stream.recv.clone() {
        stream.runtime.spawn(async move {
            let mut recv = recv.lock().await;
            match recv.read_chunk(maxlen).await {
                Ok(None) => handle.resolve(move |_| {
                    drop(persist);
                    Ok(JObject::null())
                }),
                Ok(Some(chunk)) => {
                    let addr = addr;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            chunk.as_ptr(),
                            addr.0.byte_add(offset as usize),
                            chunk.len(),
                        );
                    }
                    let read = chunk.len();
                    handle.resolve(move |env| {
                        drop(persist);
                        Ok(env
                            .call_static_method(
                                "java/lang/Long",
                                "valueOf",
                                "(J)Ljava/lang/Long;",
                                &[JValue::Long(read as i64)],
                            )?
                            .l()?)
                    })
                }
                Err(e) => handle.reject_with_cleanup(e, move || drop(persist)),
            }
        });
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_readIrohStreamByteArray)]
fn read_iroh_stream_bytearray<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    stream: JObject<'local>,
    maxlen: jlong,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let stream = unsafe { IrohStream::get_from_jobject(env, stream)? };
    let handle = CallbackHandle {
        future,
        sender: stream.sender.clone(),
    };
    if let Some(recv) = stream.recv.clone() {
        stream.runtime.spawn(async move {
            let mut recv = recv.lock().await;
            match recv.read_chunk(maxlen as usize).await {
                Ok(None) => handle.resolve(|_| Ok(JObject::null())),
                Ok(Some(chunk)) => {
                    handle.resolve(move |env| Ok(env.byte_array_from_slice(&chunk)?.into()))
                }
                Err(e) => handle.reject(e),
            }
        });
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_writeIrohStreamByteBuffer)]
fn write_iroh_stream_bytebuffer<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    stream: JObject<'local>,
    buffer: JByteBuffer<'local>,
    offset: jlong,
    len: jlong,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let persist = env.new_global_ref(&buffer)?;
    let addr = env.get_direct_buffer_address(&buffer)?;
    let cap = env.get_direct_buffer_capacity(&buffer)?;
    if cap < ((offset as usize) + (len as usize)) {
        return Err(anyhow!(
            "ByteBuffer too small! Requested offset and length are {offset} and {len}, but it's only {cap} long!"
        ));
    }
    let future = env.new_global_ref(future)?;
    let buf = unsafe { std::slice::from_raw_parts(addr.byte_add(offset as usize), len as usize) };
    let stream = unsafe { IrohStream::get_from_jobject(env, stream)? };
    let handle = CallbackHandle {
        future,
        sender: stream.sender.clone(),
    };
    if let Some(send) = stream.send.clone() {
        stream.runtime.spawn(async move {
            let mut send = send.lock().await;
            match send.write_all(buf).await {
                Ok(()) => handle.resolve(move |_| {
                    drop(persist);
                    Ok(JObject::null())
                }),
                Err(e) => handle.reject_with_cleanup(e, move || drop(persist)),
            }
        });
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_writeIrohStreamByteArray)]
fn write_iroh_stream_bytearray<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    stream: JObject<'local>,
    array: JByteArray<'local>,
    offset: jlong,
    len: jlong,
    future: JObject<'local>,
) -> anyhow::Result<()> {
    let future = env.new_global_ref(future)?;
    let mut buf = vec![0i8; len as usize];
    env.get_byte_array_region(array, offset as jsize, &mut buf)?;
    let stream = unsafe { IrohStream::get_from_jobject(env, stream)? };
    let handle = CallbackHandle {
        future,
        sender: stream.sender.clone(),
    };
    if let Some(send) = stream.send.clone() {
        stream.runtime.spawn(async move {
            let mut send = send.lock().await;
            match send.write_all(buf.as_bytes()).await {
                Ok(()) => handle.resolve(move |_| Ok(JObject::null())),
                Err(e) => handle.reject(e),
            }
        });
    }
    Ok(())
}

#[export(Java_link_e4mc_iroh_Native_sanitizeTicket)]
fn sanitize_ticket<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    ticket: JString<'local>,
) -> anyhow::Result<JString<'local>> {
    let ticket: String = env.get_string(&ticket)?.into();
    let mut ticket: EndpointAddr = EndpointTicket::from_str(&ticket)?.into();
    retain_direct_addrs(&mut ticket);
    let ticket = EndpointTicket::new(ticket);
    Ok(env.new_string(ticket.to_string())?)
}

#[export(Java_link_e4mc_iroh_Native_debugInfo)]
fn debug_info<'local>(
    env: &mut JNIEnv<'local>,
    class: JClass<'local>,
    connection: JObject<'local>,
) -> anyhow::Result<JString<'local>> {
    let connection = unsafe { IrohConnection::get_from_jobject(env, &connection)? }.clone();
    let mut result = String::new();
    for path in connection.connection.paths().into_iter() {
        let local_addr = match path.local_addr() {
            iroh::endpoint::LocalTransportAddr::Ip(Some(std::net::IpAddr::V4(v4))) => {
                if v4.is_private() {
                    "ip v4 priv"
                } else if v4.is_link_local() {
                    "ip v4 lloc"
                } else if v4.is_loopback() {
                    "ip v4 loop"
                } else {
                   "ip v4 glob"
                }
            }
            iroh::endpoint::LocalTransportAddr::Ip(Some(std::net::IpAddr::V6(v6))) => {
                if v6.is_unique_local() {
                    "ip v6 priv"
                } else if v6.is_unicast_link_local() {
                    "ip v6 lloc"
                } else {
                    "ip v6 glob"
                }
            }
            iroh::endpoint::LocalTransportAddr::Ip(None) => "ip unk unk",
            iroh::endpoint::LocalTransportAddr::Relay(relay) => &format!("relay {relay}"),
            iroh::endpoint::LocalTransportAddr::Custom(_) => "custom",
            _ => "unk",
        };
        let remote_addr = match path.remote_addr() {
            iroh::TransportAddr::Ip(SocketAddr::V4(v4)) => {
                if v4.ip().is_private() {
                    "ip v4 priv"
                } else if v4.ip().is_link_local() {
                    "ip v4 lloc"
                } else if v4.ip().is_loopback() {
                    "ip v4 loop"
                } else {
                   "ip v4 glob"
                }
            }
            iroh::TransportAddr::Ip(SocketAddr::V6(v6)) => {
                if v6.ip().is_unique_local() {
                    "ip v6 priv"
                } else if v6.ip().is_unicast_link_local() {
                    "ip v6 lloc"
                } else {
                    "ip v6 glob"
                }
            }
            iroh::TransportAddr::Relay(relay) => &format!("relay {relay}"),
            iroh::TransportAddr::Custom(_) => "custom",
            _ => "unk",
        };
        result += &format!(
            "path {} active {} rtt {} local {local_addr} remote {remote_addr}\n",
            path.id(),
            path.is_selected(),
            path.rtt().as_secs_f64() * 1000.
        );
    }
    Ok(env.new_string(result)?)
}
