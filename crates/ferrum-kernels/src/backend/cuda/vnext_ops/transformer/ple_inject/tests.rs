use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

fn grid(elements: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (elements.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[test]
#[ignore = "requires CUDA with BF16"]
fn packed_history_and_media_rows_follow_current_participants() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(crate::ptx::PLE_INJECT))
        .unwrap();
    let convolution = module.load_function("ple_convolve").unwrap();
    let commit = module.load_function("ple_commit").unwrap();
    let decode = module.load_function("ple_decode").unwrap();
    let visual_module = ctx
        .load_module(Ptx::from_src(crate::ptx::RESIDUAL_ADD))
        .unwrap();
    let select = visual_module
        .load_function("vnext_visual_row_select_bf16")
        .unwrap();

    let hyper = 8192usize;
    let taps = 4usize;
    let dilation = 3usize;
    let history = (taps - 1) * dilation;
    let stride = hyper * history + 2; // guards surround every owner's history
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| {
                let x = ((i.wrapping_mul(101) + seed * 73) % 257) as f32 / 64. - 2.;
                (x.to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>()
    };
    let states = values(stride * 34, 1);
    let actual_state = stream.clone_htod(&states).unwrap();
    let reference_state = stream.clone_htod(&states).unwrap();
    let weight = stream.clone_htod(&values(hyper * taps, 2)).unwrap();
    let wp = weight.device_ptr(&stream).0;
    let (hidden, taps_i, dil, hist) = (hyper as i32, taps as i32, dilation as i32, history as i32);
    // Reorder surviving owners, admit a fresh owner, and shrink the next wave.
    for (step, owners) in [
        (0..32).collect::<Vec<_>>(),
        (2..34).rev().collect(),
        vec![3, 33, 0],
        vec![1],
    ]
    .into_iter()
    .enumerate()
    {
        let n = owners.len() * hyper;
        let host_x = values(n, step + 3);
        let host_v = values(n, step + 9);
        let mask = (0..owners.len())
            .map(|row| if (row + step) % 3 == 0 { 0xfdu8 } else { 0u8 })
            .collect::<Vec<_>>();
        let mut visual = host_v.clone();
        for (row, m) in mask.iter().enumerate() {
            if *m == 0 {
                visual[row * hyper..(row + 1) * hyper].fill(0x7fc1);
            }
        }
        let text = stream.clone_htod(&host_x).unwrap();
        let v = stream.clone_htod(&visual).unwrap();
        let m = stream.clone_htod(&mask).unwrap();
        let x = stream.alloc_zeros::<u16>(n).unwrap();
        let xp = x.device_ptr(&stream).0;
        let (tp, vp, mp) = (
            text.device_ptr(&stream).0,
            v.device_ptr(&stream).0,
            m.device_ptr(&stream).0,
        );
        let (elements, cols) = (n as u64, hyper as u64);
        let mut call = stream.launch_builder(&select);
        call.arg(&tp)
            .arg(&vp)
            .arg(&mp)
            .arg(&xp)
            .arg(&elements)
            .arg(&cols);
        unsafe { call.launch(grid(n)) }.unwrap();
        let selected = stream.clone_dtoh(&x).unwrap();
        for (row, &m) in mask.iter().enumerate() {
            let span = row * hyper..(row + 1) * hyper;
            assert_eq!(
                &selected[span.clone()],
                if m == 0 { &host_x[span] } else { &host_v[span] }
            );
        }

        let gated = stream.clone_htod(&values(n, step + 6)).unwrap();
        let normalized = stream.clone_htod(&values(n, step + 13)).unwrap();
        let gp = gated.device_ptr(&stream).0;
        let np = normalized.device_ptr(&stream).0;
        let output = stream.alloc_zeros::<u16>(n).unwrap();
        let reference = stream.alloc_zeros::<u16>(n).unwrap();
        let out = output.device_ptr(&stream).0;
        let ref_out = reference.device_ptr(&stream).0;
        let table = owners
            .iter()
            .map(|owner| actual_state.device_ptr(&stream).0 + ((owner * stride + 1) * 2) as u64)
            .collect::<Vec<_>>();
        let table = stream.clone_htod(&table).unwrap();
        let table_ptr = table.device_ptr(&stream).0;
        for (row, owner) in owners.iter().enumerate() {
            let start = (row * hyper * 2) as u64;
            let (xr, gr, nr, yr) = (xp + start, gp + start, np + start, ref_out + start);
            let state = reference_state.device_ptr(&stream).0 + ((owner * stride + 1) * 2) as u64;
            let one = 1i32;
            let mut call = stream.launch_builder(&convolution);
            call.arg(&xr)
                .arg(&gr)
                .arg(&nr)
                .arg(&wp)
                .arg(&state)
                .arg(&yr)
                .arg(&hidden)
                .arg(&taps_i)
                .arg(&dil)
                .arg(&hist)
                .arg(&cols);
            unsafe { call.launch(grid(hyper)) }.unwrap();
            let mut call = stream.launch_builder(&commit);
            call.arg(&nr).arg(&state).arg(&hidden).arg(&hist).arg(&one);
            unsafe { call.launch(grid(hyper)) }.unwrap();
        }
        let mut call = stream.launch_builder(&decode);
        call.arg(&xp)
            .arg(&gp)
            .arg(&np)
            .arg(&wp)
            .arg(&table_ptr)
            .arg(&out)
            .arg(&hidden)
            .arg(&taps_i)
            .arg(&dil)
            .arg(&hist)
            .arg(&elements);
        unsafe { call.launch(grid(n)) }.unwrap();
        assert_eq!(
            stream.clone_dtoh(&output).unwrap(),
            stream.clone_dtoh(&reference).unwrap()
        );
        let actual = stream.clone_dtoh(&actual_state).unwrap();
        assert_eq!(actual, stream.clone_dtoh(&reference_state).unwrap());
        for owner in 0..34 {
            assert_eq!(actual[owner * stride], states[owner * stride]);
            assert_eq!(
                actual[(owner + 1) * stride - 1],
                states[(owner + 1) * stride - 1]
            );
        }
    }
}
