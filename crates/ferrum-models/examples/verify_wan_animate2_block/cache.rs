use anyhow::{ensure, Context, Result};
use ferrum_models::wan::animate2::{
    block,
    pose_cache::{
        HostPoseStorage, PoseBranchCache, PoseCacheDtype, PoseCacheSelection, PoseWindowKey,
    },
    WIDTH,
};
use ferrum_models::wan::rope::WanPatchGrid;
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{
    HostMemoryAccount, HostMemoryClass, ManagedHostBytes, ManagedHostTensor, ProgramValueId,
};
use sha2::{Digest, Sha256};

pub(super) struct CacheProbe<'a> {
    pub(super) cold: &'a SafetensorsArchive,
    pub(super) dtype: PoseCacheDtype,
    pub(super) device: bool,
}

/// Start from the previous diffusion call. The reference hit tensor is used
/// only to measure the independently reconstructed cache input.
pub(super) fn read(
    probe: &CacheProbe<'_>,
    hot: &SafetensorsArchive,
    host: &HostMemoryAccount,
    grid: WanPatchGrid,
) -> Result<(ManagedHostBytes, serde_json::Value)> {
    let cold = probe.cold.tensor("block0.pose.input")?;
    let hot_input = hot.tensor("block0.hit.input")?;
    let rows = grid.rows()?;
    ensure!(
        cold.dtype() == safetensors::Dtype::BF16
            && hot_input.dtype() == cold.dtype()
            && cold.shape() == [1, rows, WIDTH]
            && hot_input.shape() == cold.shape(),
        "cache probe requires cold and hit BF16 captures of the same geometry"
    );
    let key = window_key(probe, hot, grid)?;
    let port = ProgramValueId::new(block::X)?;
    let bytes = probe.dtype.block_bytes(&key)?;
    let storage = HostPoseStorage::new(host.clone(), port.clone(), probe.dtype);
    let mut cache = PoseBranchCache::new(storage, 1, bytes)?;
    let mut x = host.allocate_zeroed(HostMemoryClass::InputPreprocess, cold.bytes().len())?;
    x.as_mut().copy_from_slice(cold.bytes());
    let source = ManagedHostTensor::new(port, key.bf16_spec()?, x.freeze())?;
    let PoseCacheSelection::Miss(mut fill) = cache.select(key.clone())? else {
        anyhow::bail!("unexpected cache hit on first selection");
    };
    fill.put(0, &source)?;
    fill.commit()?;
    drop(source);
    let PoseCacheSelection::Hit(hit) = cache.select(key)? else {
        anyhow::bail!("completed pose window could not be read back");
    };
    let x = hit.take(0)?;
    let mut unequal = 0;
    let mut max_absolute = 0.0f32;
    for (actual, expected) in x
        .bytes()
        .bytes()
        .chunks_exact(2)
        .zip(hot_input.bytes().chunks_exact(2))
    {
        unequal += usize::from(actual != expected);
        let decode = |b: &[u8]| half::bf16::from_le_bytes([b[0], b[1]]).to_f32();
        let diff = (decode(actual) - decode(expected)).abs();
        ensure!(
            diff.is_finite(),
            "cache readback contains a nonfinite value"
        );
        max_absolute = max_absolute.max(diff);
    }
    ensure!(
        probe.dtype != PoseCacheDtype::Bf16 || unequal == 0,
        "lossless BF16 cache input differs from the frozen warm call"
    );
    let result = serde_json::json!({"storage":"cpu","dtype":format!("{:?}",probe.dtype),"resident_bytes":cache.resident_bytes(),
        "decoded_elements":cold.bytes().len()/2,"unequal_bf16_elements":unequal,"max_abs":max_absolute});
    Ok((x.bytes().clone(), result))
}
pub(super) fn window_key(
    probe: &CacheProbe<'_>,
    hot: &SafetensorsArchive,
    grid: WanPatchGrid,
) -> Result<PoseWindowKey> {
    let pose = probe.cold.tensor("dit.pose_latents")?;
    let next_pose = hot.tensor("dit.pose_latents")?;
    ensure!(
        pose.dtype() == next_pose.dtype()
            && pose.shape() == next_pose.shape()
            && pose.bytes() == next_pose.bytes(),
        "cold and hit captures use different pose conditioning"
    );
    Ok(PoseWindowKey::new(
        Sha256::digest(pose.bytes()).into(),
        (0..grid.frames as usize).collect(),
        (grid.rows()? / u64::from(grid.frames)).try_into()?,
        WIDTH.try_into()?,
    )?)
}

pub(super) fn probe<'a>(
    cold: &'a SafetensorsArchive,
    raw: &std::ffi::OsStr,
) -> Result<CacheProbe<'a>> {
    let (dtype, device) = match raw.to_str().context("invalid cache dtype")? {
        "bf16" => (PoseCacheDtype::Bf16, false),
        "int8" => (PoseCacheDtype::Int8ConvRot, false),
        "gpu-bf16" => (PoseCacheDtype::Bf16, true),
        "gpu-int8" => (PoseCacheDtype::Int8ConvRot, true),
        _ => anyhow::bail!("cache mode must be bf16, int8, gpu-bf16 or gpu-int8"),
    };
    Ok(CacheProbe {
        cold,
        dtype,
        device,
    })
}
