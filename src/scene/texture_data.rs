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
