//! Optional markers for Flo scene extract (examples attach these when needed).

use bevy::prelude::*;

/// Override material color when entity has no `StandardMaterial` (e.g. custom WGSL materials).
#[derive(Component, Clone, Copy, Debug)]
pub struct FloSurface {
    pub color: [f32; 4],
    pub unlit: bool,
}

impl FloSurface {
    pub fn unlit(color: [f32; 4]) -> Self {
        Self { color, unlit: true }
    }

    pub fn lit(color: [f32; 4]) -> Self {
        Self { color, unlit: false }
    }
}

/// Re-read mesh geometry every frame (animated / simulated meshes).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct FloDynamicMesh;
