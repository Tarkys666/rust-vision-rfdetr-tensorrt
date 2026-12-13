use anyhow::{Context, Result};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, IDXGIOutput1, IDXGIOutputDuplication,
    DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
};

/// Native DXGI Desktop Duplication capturer with zero-allocation 2x2 area-averaged LUT preprocessing.
pub struct DxgiCapturer {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    output1: IDXGIOutput1,
    duplication: IDXGIOutputDuplication,
    staging: Option<ID3D11Texture2D>,
    pub width: u32,
    pub height: u32,
    pub input_size: usize,
    lut_r: [f32; 256],
    lut_g: [f32; 256],
    lut_b: [f32; 256],
    x0_map: Vec<usize>,
    x1_map: Vec<usize>,
    y0_map: Vec<usize>,
    y1_map: Vec<usize>,
}

impl DxgiCapturer {
    pub fn new(output_idx: u32, input_size: usize) -> Result<Self> {
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().context("CreateDXGIFactory1 failed")?;
            let mut found: Option<(IDXGIAdapter1, IDXGIOutput1)> = None;
            let mut seen = 0u32;

            'outer: for a_idx in 0..8 {
                let Ok(adapter) = factory.EnumAdapters1(a_idx) else {
                    break;
                };
                for o_idx in 0..8 {
                    let Ok(output) = adapter.EnumOutputs(o_idx) else {
                        break;
                    };
                    if seen == output_idx {
                        let output1: IDXGIOutput1 = output.cast()?;
                        found = Some((adapter, output1));
                        break 'outer;
                    }
                    seen += 1;
                }
            }

            let (adapter, output1) =
                found.with_context(|| format!("DXGI output {} not found", output_idx))?;

            let desc = output1.GetDesc()?;
            let width = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left) as u32;
            let height = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top) as u32;

            let feature_levels = [D3D_FEATURE_LEVEL_11_0];
            let mut device = None;
            let mut context = None;
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .context("D3D11CreateDevice failed")?;

            let device = device.context("D3D11 device missing")?;
            let context = context.context("D3D11 context missing")?;
            let duplication = output1
                .DuplicateOutput(&device)
                .context("DuplicateOutput failed")?;

            // Precompute ImageNet normalization LUTs (eliminates all float divisions per pixel!)
            let mut lut_r = [0.0f32; 256];
            let mut lut_g = [0.0f32; 256];
            let mut lut_b = [0.0f32; 256];
            for i in 0..256 {
                let v = i as f32 / 255.0;
                lut_r[i] = (v - 0.485) / 0.229;
                lut_g[i] = (v - 0.456) / 0.224;
                lut_b[i] = (v - 0.406) / 0.225;
            }

            let (x0_map, x1_map, y0_map, y1_map) = Self::build_maps(width, height, input_size);

            Ok(Self {
                device,
                context,
                output1,
                duplication,
                staging: None,
                width,
                height,
                input_size,
                lut_r,
                lut_g,
                lut_b,
                x0_map,
                x1_map,
                y0_map,
                y1_map,
            })
        }
    }

    /// Precomputes 2x2 box-area sampling offsets per output pixel (eliminates nearest-neighbor aliasing/flicker).
    fn build_maps(
        width: u32,
        height: u32,
        input_size: usize,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut x0_map = Vec::with_capacity(input_size);
        let mut x1_map = Vec::with_capacity(input_size);
        let mut y0_map = Vec::with_capacity(input_size);
        let mut y1_map = Vec::with_capacity(input_size);
        let max_x = width.saturating_sub(1) as usize;
        let max_y = height.saturating_sub(1) as usize;
        let scale_x = width as f32 / input_size as f32;
        let scale_y = height as f32 / input_size as f32;

        for x in 0..input_size {
            let sx0 = (((x as f32 + 0.25) * scale_x) as usize).min(max_x);
            let sx1 = (((x as f32 + 0.75) * scale_x) as usize).min(max_x);
            x0_map.push(sx0 * 4);
            x1_map.push(sx1 * 4);
        }
        for y in 0..input_size {
            let sy0 = (((y as f32 + 0.25) * scale_y) as usize).min(max_y);
            let sy1 = (((y as f32 + 0.75) * scale_y) as usize).min(max_y);
            y0_map.push(sy0);
            y1_map.push(sy1);
        }
        (x0_map, x1_map, y0_map, y1_map)
    }

    fn recreate_duplication(&mut self) -> Result<()> {
        unsafe {
            self.staging = None;
            let desc = self.output1.GetDesc()?;
            self.width = (desc.DesktopCoordinates.right - desc.DesktopCoordinates.left) as u32;
            self.height = (desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top) as u32;
            let (x0, x1, y0, y1) = Self::build_maps(self.width, self.height, self.input_size);
            self.x0_map = x0;
            self.x1_map = x1;
            self.y0_map = y0;
            self.y1_map = y1;
            self.duplication = self
                .output1
                .DuplicateOutput(&self.device)
                .context("Recreate DuplicateOutput failed")?;
            Ok(())
        }
    }

    /// Captures the latest desktop frame into a pre-allocated [3 * N * N] NCHW f32 tensor
    /// using fast 2x2 area averaging + ImageNet LUT.
    /// Returns Ok(true) if a new frame was captured, Ok(false) on timeout (screen unchanged).
    pub fn grab_into_nchw(&mut self, dst: &mut [f32], timeout_ms: u32) -> Result<bool> {
        let n = self.input_size;
        debug_assert_eq!(dst.len(), 3 * n * n);
        unsafe {
            let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut resource = None;
            match self
                .duplication
                .AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource)
            {
                Ok(()) => {}
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(false),
                Err(e) if e.code() == DXGI_ERROR_ACCESS_LOST => {
                    let _ = self.recreate_duplication();
                    return Ok(false);
                }
                Err(e) => return Err(e.into()),
            }

            let tex: ID3D11Texture2D = match resource {
                Some(r) => r.cast()?,
                None => {
                    let _ = self.duplication.ReleaseFrame();
                    return Ok(false);
                }
            };

            let mut src_desc = D3D11_TEXTURE2D_DESC::default();
            tex.GetDesc(&mut src_desc);

            if src_desc.Width != self.width || src_desc.Height != self.height {
                self.width = src_desc.Width;
                self.height = src_desc.Height;
                let (x0, x1, y0, y1) = Self::build_maps(self.width, self.height, self.input_size);
                self.x0_map = x0;
                self.x1_map = x1;
                self.y0_map = y0;
                self.y1_map = y1;
                self.staging = None;
            }

            if self.staging.is_none() {
                let mut stg_desc = src_desc;
                stg_desc.Usage = D3D11_USAGE_STAGING;
                stg_desc.BindFlags = 0;
                stg_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                stg_desc.MiscFlags = 0;
                let mut stg = None;
                self.device.CreateTexture2D(&stg_desc, None, Some(&mut stg))?;
                self.staging = stg;
            }

            let staging = self.staging.as_ref().unwrap();
            self.context.CopyResource(staging, &tex);

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            let map_res = self.context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped));
            if map_res.is_ok() {
                let base_ptr = mapped.pData as *const u8;
                let pitch = mapped.RowPitch as usize;
                let plane = n * n;
                let (r_plane, rest) = dst.split_at_mut(plane);
                let (g_plane, b_plane) = rest.split_at_mut(plane);

                let lut_r = &self.lut_r;
                let lut_g = &self.lut_g;
                let lut_b = &self.lut_b;
                let x0_map = &self.x0_map;
                let x1_map = &self.x1_map;
                let y0_map = &self.y0_map;
                let y1_map = &self.y1_map;

                for dy in 0..n {
                    let row0 = base_ptr.add(*y0_map.get_unchecked(dy) * pitch);
                    let row1 = base_ptr.add(*y1_map.get_unchecked(dy) * pitch);
                    let row_off = dy * n;
                    for dx in 0..n {
                        let ox0 = *x0_map.get_unchecked(dx);
                        let ox1 = *x1_map.get_unchecked(dx);
                        let p00 = row0.add(ox0);
                        let p01 = row0.add(ox1);
                        let p10 = row1.add(ox0);
                        let p11 = row1.add(ox1);
                        // 2x2 area-averaged BGRA -> ImageNet normalized RGB
                        let b = ((*p00 as usize)
                            + (*p01 as usize)
                            + (*p10 as usize)
                            + (*p11 as usize)
                            + 2)
                            >> 2;
                        let g = ((*p00.add(1) as usize)
                            + (*p01.add(1) as usize)
                            + (*p10.add(1) as usize)
                            + (*p11.add(1) as usize)
                            + 2)
                            >> 2;
                        let r = ((*p00.add(2) as usize)
                            + (*p01.add(2) as usize)
                            + (*p10.add(2) as usize)
                            + (*p11.add(2) as usize)
                            + 2)
                            >> 2;
                        *r_plane.get_unchecked_mut(row_off + dx) = *lut_r.get_unchecked(r);
                        *g_plane.get_unchecked_mut(row_off + dx) = *lut_g.get_unchecked(g);
                        *b_plane.get_unchecked_mut(row_off + dx) = *lut_b.get_unchecked(b);
                    }
                }
                self.context.Unmap(staging, 0);
            }

            let _ = self.duplication.ReleaseFrame();
            Ok(true)
        }
    }
}
