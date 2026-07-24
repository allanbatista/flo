//! Deterministic parity scenes for flo vs Bevy comparison.
//!
//! SCENE=<name> selects the scene; BACKEND=bevy renders with wgpu, otherwise
//! flo (FLO_BACKEND=vulkan|opengl). The camera is static so screenshots are
//! reproducible. scripts/parity_check.sh drives this.
//!
//!   SCENE=basic BACKEND=bevy   cargo run --release --example parity_lab
//!   SCENE=basic FLO_BACKEND=vulkan cargo run --release --example parity_lab

use bevy::asset::RenderAssetUsages;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::image::Image;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::settings::WgpuSettings;
use bevy::render::RenderPlugin;
use flo::FloRenderPlugin;

fn scene_name() -> String {
    std::env::var("SCENE").unwrap_or_else(|_| "basic".into())
}

fn main() {
    let bevy_native = std::env::var("BACKEND").is_ok_and(|b| b == "bevy");
    let mut app = App::new();
    if bevy_native {
        app.add_plugins(DefaultPlugins);
    } else {
        app.add_plugins(DefaultPlugins.set(RenderPlugin {
            render_creation: WgpuSettings {
                backends: None,
                ..default()
            }
            .into(),
            ..default()
        }))
        .add_plugins(FloRenderPlugin::default());
    }
    app.add_systems(Startup, setup).run();
}

/// Shared camera + key light, so every scene frames the same way.
fn spawn_common(commands: &mut Commands, fog: bool) {
    let mut cam = commands.spawn((
        Camera3d::default(),
        // Flo tonemaps ACES fitted today; align the Bevy reference until Phase 3.
        Tonemapping::AcesFitted,
        Transform::from_xyz(0.0, 3.0, 7.0).looking_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y),
    ));
    if fog {
        cam.insert(DistanceFog {
            color: Color::srgb(0.6, 0.65, 0.7),
            falloff: FogFalloff::Exponential { density: 0.12 },
            ..default()
        });
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn ground(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(14.0, 14.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.4, 0.5, 0.4),
            ..default()
        })),
    ));
}

/// RGB → RGB565 little-endian (BC1 endpoint).
fn rgb565(r: u8, g: u8, b: u8) -> [u8; 2] {
    let v = ((r as u16 >> 3) << 11) | ((g as u16 >> 2) << 5) | (b as u16 >> 3);
    v.to_le_bytes()
}

/// BC1 block for a solid color: endpoints equal, all indices = 0.
fn bc1_solid(r: u8, g: u8, b: u8) -> [u8; 8] {
    let c = rgb565(r, g, b);
    [c[0], c[1], c[0], c[1], 0, 0, 0, 0]
}

/// 8×8 BC1 texture, 2×2 blocks colored per quadrant.
fn make_bc1(images: &mut Assets<Image>) -> Handle<Image> {
    let mut bytes = Vec::new();
    // Block order is row-major: TL, TR, BL, BR.
    bytes.extend(bc1_solid(220, 40, 40)); // red
    bytes.extend(bc1_solid(40, 200, 40)); // green
    bytes.extend(bc1_solid(40, 60, 220)); // blue
    bytes.extend(bc1_solid(230, 210, 40)); // yellow
    images.add(Image::new(
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Bc1RgbaUnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    ))
}

/// 16×16 Rgba32Float diagonal gradient.
fn make_float(images: &mut Assets<Image>) -> Handle<Image> {
    let n = 16u32;
    let mut bytes = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / (n - 1) as f32;
            let v = y as f32 / (n - 1) as f32;
            for c in [u, v, 1.0 - u, 1.0f32] {
                bytes.extend(c.to_le_bytes());
            }
        }
    }
    images.add(Image::new(
        Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::RENDER_WORLD,
    ))
}

/// 16×16 single-channel R8 gradient (samples as red).
fn make_r8(images: &mut Assets<Image>) -> Handle<Image> {
    let n = 16u32;
    let mut bytes = Vec::new();
    for y in 0..n {
        for _x in 0..n {
            bytes.push((y * 255 / (n - 1)) as u8);
        }
    }
    images.add(Image::new(
        Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    ))
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let scene = scene_name();
    let fog = scene == "fog";
    spawn_common(&mut commands, fog);
    ground(&mut commands, &mut meshes, &mut materials);

    match scene.as_str() {
        "textures" => {
            let cube = meshes.add(Cuboid::default());
            let texs = [
                make_bc1(&mut images),
                make_float(&mut images),
                make_r8(&mut images),
            ];
            for (i, tex) in texs.into_iter().enumerate() {
                commands.spawn((
                    Mesh3d(cube.clone()),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color_texture: Some(tex),
                        // Unlit so the comparison is the texture itself, not lighting.
                        unlit: true,
                        ..default()
                    })),
                    Transform::from_xyz(-2.6 + i as f32 * 2.6, 0.7, 1.0),
                ));
            }
        }
        "alpha" => {
            let sphere = meshes.add(Sphere::new(0.5));
            for (i, (mode, color)) in [
                (AlphaMode::Blend, Color::srgba(0.2, 0.4, 1.0, 0.5)),
                (AlphaMode::Premultiplied, Color::srgba(0.2, 1.0, 0.4, 0.5)),
                (AlphaMode::Add, Color::srgba(1.0, 0.8, 0.2, 0.6)),
                (AlphaMode::Multiply, Color::srgba(0.9, 0.3, 0.3, 0.7)),
            ]
            .into_iter()
            .enumerate()
            {
                commands.spawn((
                    Mesh3d(sphere.clone()),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: color,
                        alpha_mode: mode,
                        ..default()
                    })),
                    Transform::from_xyz(-2.7 + i as f32 * 1.8, 0.6, 1.5),
                ));
            }
        }
        // "basic" and "fog" share the same geometry (fog adds the component).
        _ => {
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::default())),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.8, 0.3, 0.2),
                    ..default()
                })),
                Transform::from_xyz(0.0, 0.5, 0.0),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Sphere::new(0.6))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.3, 0.4, 0.85),
                    perceptual_roughness: 0.3,
                    metallic: 0.7,
                    ..default()
                })),
                Transform::from_xyz(-2.0, 0.6, 1.0),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(0.8, 1.6, 0.8))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.85, 0.75, 0.2),
                    ..default()
                })),
                Transform::from_xyz(2.2, 0.8, -0.5),
            ));
        }
    }
}
