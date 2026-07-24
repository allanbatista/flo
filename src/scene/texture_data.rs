//! CPU-side texture bytes (backend-agnostic).

/// Texture addressing: 0 = clamp-to-edge, 1 = repeat, 2 = mirrored repeat.
pub const WRAP_CLAMP: u8 = 0;
pub const WRAP_REPEAT: u8 = 1;
pub const WRAP_MIRROR: u8 = 2;

/// Backend-agnostic sampler settings (mirrors Bevy's `ImageSampler`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SamplerDesc {
    pub mag_linear: bool,
    pub min_linear: bool,
    pub wrap_u: u8,
    pub wrap_v: u8,
}

impl Default for SamplerDesc {
    /// Bevy `ImagePlugin::default()`: linear filtering, clamp-to-edge.
    fn default() -> Self {
        Self {
            mag_linear: true,
            min_linear: true,
            wrap_u: WRAP_CLAMP,
            wrap_v: WRAP_CLAMP,
        }
    }
}

#[derive(Clone)]
pub struct TextureData {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Base-color / emissive → true (sRGB). MR / normal / AO → false (linear).
    pub srgb: bool,
    pub sampler: SamplerDesc,
}

impl TextureData {
    pub fn new(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
            srgb: true,
            sampler: SamplerDesc::default(),
        }
    }

    pub fn new_linear(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
            srgb: false,
            sampler: SamplerDesc::default(),
        }
    }

    pub fn placeholder() -> Self {
        let pixels = vec![
            128, 0, 128, 255, 255, 0, 255, 255, 255, 0, 255, 255, 128, 0, 128, 255,
        ];
        Self {
            pixels,
            width: 2,
            height: 2,
            srgb: true,
            sampler: SamplerDesc::default(),
        }
    }
}

/// Logical texture format (subset of wgpu the flo scene path uploads).
/// Each backend maps this to its native format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexFormat {
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    R8Unorm,
    Rg8Unorm,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rgba32Float,
    /// Shared-exponent packed RGB (used by tonemapping LUTs).
    Rgb9e5Ufloat,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc5RgUnorm,
    Bc6hRgbUfloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
}

impl TexFormat {
    pub fn is_compressed(self) -> bool {
        use TexFormat::*;
        matches!(
            self,
            Bc1RgbaUnorm
                | Bc1RgbaUnormSrgb
                | Bc2RgbaUnorm
                | Bc2RgbaUnormSrgb
                | Bc3RgbaUnorm
                | Bc3RgbaUnormSrgb
                | Bc4RUnorm
                | Bc5RgUnorm
                | Bc6hRgbUfloat
                | Bc7RgbaUnorm
                | Bc7RgbaUnormSrgb
        )
    }

    pub fn is_srgb(self) -> bool {
        use TexFormat::*;
        matches!(
            self,
            Rgba8UnormSrgb
                | Bgra8UnormSrgb
                | Bc1RgbaUnormSrgb
                | Bc2RgbaUnormSrgb
                | Bc3RgbaUnormSrgb
                | Bc7RgbaUnormSrgb
        )
    }

    /// (block width, block height). 1×1 for uncompressed, 4×4 for BCn.
    pub fn block_dims(self) -> (u32, u32) {
        if self.is_compressed() {
            (4, 4)
        } else {
            (1, 1)
        }
    }

    /// Bytes per block (compressed) or per pixel (uncompressed).
    pub fn block_bytes(self) -> u32 {
        use TexFormat::*;
        match self {
            R8Unorm => 1,
            Rg8Unorm | R16Float => 2,
            Rgba8Unorm | Rgba8UnormSrgb | Bgra8Unorm | Bgra8UnormSrgb | Rg16Float | R32Float
            | Rgb9e5Ufloat => 4,
            Rgba16Float => 8,
            Rgba32Float => 16,
            // Compressed 4×4 blocks:
            Bc1RgbaUnorm | Bc1RgbaUnormSrgb | Bc4RUnorm => 8,
            Bc2RgbaUnorm | Bc2RgbaUnormSrgb | Bc3RgbaUnorm | Bc3RgbaUnormSrgb | Bc5RgUnorm
            | Bc6hRgbUfloat | Bc7RgbaUnorm | Bc7RgbaUnormSrgb => 16,
        }
    }

    /// Byte size of a mip level of the given pixel dimensions.
    pub fn level_bytes(self, width: u32, height: u32) -> usize {
        let (bw, bh) = self.block_dims();
        let blocks_x = width.div_ceil(bw);
        let blocks_y = height.div_ceil(bh);
        (blocks_x * blocks_y * self.block_bytes()) as usize
    }
}

/// One mip level's pixel dimensions and raw bytes.
#[derive(Clone)]
pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// A texture ready for GPU upload: logical format + mip chain + sampler.
#[derive(Clone)]
pub struct GpuImage {
    pub format: TexFormat,
    pub mips: Vec<MipLevel>,
    pub sampler: SamplerDesc,
}

impl GpuImage {
    /// Single-level RGBA8 (used for backend default 1×1 textures).
    pub fn rgba8(pixels: Vec<u8>, width: u32, height: u32, srgb: bool) -> Self {
        Self {
            format: if srgb {
                TexFormat::Rgba8UnormSrgb
            } else {
                TexFormat::Rgba8Unorm
            },
            mips: vec![MipLevel {
                width,
                height,
                bytes: pixels,
            }],
            sampler: SamplerDesc::default(),
        }
    }

    pub fn width(&self) -> u32 {
        self.mips.first().map(|m| m.width).unwrap_or(1)
    }

    pub fn height(&self) -> u32 {
        self.mips.first().map(|m| m.height).unwrap_or(1)
    }
}
