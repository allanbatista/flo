//! Deterministic parity scenes for flo vs Bevy comparison.
//!
//! SCENE=<name> selects the scene; BACKEND=bevy renders with wgpu, otherwise
//! flo (FLO_BACKEND=vulkan|opengl). The camera is static so screenshots are
//! reproducible. scripts/parity_check.sh drives this.
//!
//!   SCENE=basic BACKEND=bevy   cargo run --release --example parity_lab
//!   SCENE=basic FLO_BACKEND=vulkan cargo run --release --example parity_lab

use bevy::asset::RenderAssetUsages;
use bevy::image::Image;
use bevy::core_pipeline::tonemapping::Tonemapping;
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
    // FPS scenes run uncapped so culling/perf differences are measurable.
    let window = if std::env::var("FPS").is_ok_and(|v| v == "1") {
        Window {
            present_mode: bevy::window::PresentMode::AutoNoVsync,
            ..default()
        }
    } else {
        Window::default()
    };
    let window_plugin = WindowPlugin {
        primary_window: Some(window),
        ..default()
    };
    let mut app = App::new();
    if bevy_native {
        app.add_plugins(DefaultPlugins.set(window_plugin));
    } else {
        app.add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    render_creation: WgpuSettings {
                        backends: None,
                        ..default()
                    }
                    .into(),
                    ..default()
                })
                .set(window_plugin),
        )
        .add_plugins(FloRenderPlugin::default());
    }
    app.add_systems(Startup, setup);
    if scene_name() == "mutate" {
        app.add_systems(Update, mutate_once);
    }
    if std::env::var("FPS").is_ok_and(|v| v == "1") {
        app.add_systems(Update, log_fps);
    }
    app.run();
}

fn log_fps(mut logger: Local<flo::fps_logger::FpsLogger>, time: Res<Time>) {
    logger.update(&time);
}

/// Handles + one-shot guard for the `mutate` scene.
#[derive(Resource)]
struct Mutable {
    image: Handle<Image>,
    mesh: Handle<Mesh>,
    done: bool,
    tick: u64,
}

/// Once, ~2 s in, recolor the texture and reshape the mesh. Both trigger
/// AssetEvent::Modified; flo must re-upload or the t=8 s capture goes stale.
fn mutate_once(
    time: Res<Time>,
    mut mutable: Option<ResMut<Mutable>>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Some(m) = mutable.as_mut() else { return };
    // MUTATE_LOOP=1: keep mutating every ~0.3 s (VRAM-leak stress test).
    let looping = std::env::var("MUTATE_LOOP").is_ok_and(|v| v == "1");
    if looping {
        if (time.elapsed_secs() * 3.0) as u64 == m.tick {
            return;
        }
        m.tick = (time.elapsed_secs() * 3.0) as u64;
    } else if m.done || time.elapsed_secs() < 0.5 {
        // Mutate early so both flo (fast start) and Bevy (slow wgpu start) are
        // well past the trigger by the ~8 s capture — avoids timing flakiness.
        return;
    }
    if let Some(mut img) = images.get_mut(&m.image) {
        // Repaint every texel green (was red).
        if let Some(data) = img.data.as_mut() {
            for px in data.chunks_exact_mut(4) {
                px.copy_from_slice(&[40, 200, 60, 255]);
            }
        }
    }
    if let Some(mut mesh) = meshes.get_mut(&m.mesh) {
        // Replace with a taller box (visibly different silhouette).
        *mesh = Cuboid::new(1.0, 2.4, 1.0).mesh().into();
    }
    m.done = true;
}

/// TONEMAP=aces|reinhard|reinhardlum|tony|agx|blender|none|boring|pbrneutral
fn tonemap_from_env() -> Option<Tonemapping> {
    use Tonemapping::*;
    Some(match std::env::var("TONEMAP").ok()?.as_str() {
        "none" => None,
        "reinhard" => Reinhard,
        "reinhardlum" => ReinhardLuminance,
        "aces" => AcesFitted,
        "agx" => AgX,
        "boring" => SomewhatBoringDisplayTransform,
        "tony" => TonyMcMapface,
        "blender" => BlenderFilmic,
        "pbrneutral" => KhronosPbrNeutral,
        _ => return Option::None,
    })
}

/// Shared camera + key light, so every scene frames the same way.
fn spawn_common(commands: &mut Commands, fog: bool) {
    let mut cam = commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 3.0, 7.0).looking_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y),
    ));
    if let Some(tm) = tonemap_from_env() {
        cam.insert(tm);
    }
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
        "material" => {
            use bevy::math::Affine2;
            // Left: UV-tiled texture (3×3). Right: emissive material.
            let tex = make_bc1(&mut images);
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::default())),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color_texture: Some(tex),
                    uv_transform: Affine2::from_scale(Vec2::splat(3.0)),
                    ..default()
                })),
                Transform::from_xyz(-1.6, 0.6, 1.0),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Sphere::new(0.6))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.1, 0.1, 0.1),
                    emissive: LinearRgba::new(0.9, 0.2, 0.05, 1.0) * 4.0,
                    ..default()
                })),
                Transform::from_xyz(1.6, 0.6, 1.0),
            ));
        }
        "morph" => {
            use bevy::mesh::morph::{MeshMorphWeights, MorphAttributes};
            use bevy::render::mesh::VertexAttributeValues;
            // A cube whose top face bulges up via one morph target (weight 0.7).
            let mut cube = Cuboid::default().mesh().build();
            let positions =
                if let Some(VertexAttributeValues::Float32x3(p)) =
                    cube.attribute(Mesh::ATTRIBUTE_POSITION)
                {
                    p.clone()
                } else {
                    Vec::new()
                };
            // Delta per vertex: push top vertices (+Y) up and out.
            let target: Vec<MorphAttributes> = positions
                .iter()
                .map(|p| {
                    let d = if p[1] > 0.0 {
                        Vec3::new(p[0] * 0.6, 1.0, p[2] * 0.6)
                    } else {
                        Vec3::ZERO
                    };
                    MorphAttributes::new(d, Vec3::ZERO, Vec3::ZERO)
                })
                .collect();
            cube.set_morph_targets(target);
            commands.spawn((
                Mesh3d(meshes.add(cube)),
                MeshMorphWeights::Value { weights: vec![0.7] },
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.75, 0.5, 0.4),
                    ..default()
                })),
                Transform::from_xyz(0.0, 0.5, 0.0),
            ));
        }
        "shadow_point" => {
            // A point light in the middle casting cube shadows onto a floor and
            // surrounding boxes. (Overrides the shared directional key light.)
            let cube = meshes.add(Cuboid::default());
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.75, 0.5, 0.4),
                ..default()
            });
            // Boxes around the light so shadows fall in several directions.
            for (x, z) in [(-2.5, 0.0), (2.5, 0.0), (0.0, -2.5), (0.0, 2.5)] {
                commands.spawn((
                    Mesh3d(cube.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::from_xyz(x, 0.6, z),
                ));
            }
            commands.spawn((
                PointLight {
                    intensity: 4_000_000.0,
                    range: 20.0,
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::from_xyz(0.0, 2.5, 0.0),
            ));
        }
        "shadow_csm" => {
            // Objects near and far to exercise both CSM cascades.
            let cube = meshes.add(Cuboid::new(1.0, 2.0, 1.0));
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.8, 0.4, 0.3),
                ..default()
            });
            for i in 0..6 {
                commands.spawn((
                    Mesh3d(cube.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::from_xyz(-1.0, 1.0, -(i as f32) * 4.0),
                ));
            }
        }
        "layers" => {
            // Two boxes; camera (layer 0) sees only the left one on layer 0.
            use bevy::camera::visibility::RenderLayers;
            let cube = meshes.add(Cuboid::default());
            commands.spawn((
                Mesh3d(cube.clone()),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.85, 0.3, 0.2),
                    ..default()
                })),
                Transform::from_xyz(-1.5, 0.6, 0.0),
                RenderLayers::layer(0),
            ));
            commands.spawn((
                Mesh3d(cube),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.2, 0.4, 0.85),
                    ..default()
                })),
                Transform::from_xyz(1.5, 0.6, 0.0),
                // Layer 1: not visible to a default (layer 0) camera.
                RenderLayers::layer(1),
            ));
        }
        "culling" => {
            // A grid of UNIQUE meshes (distinct draw calls, no instancing) so
            // frustum culling removes real work. Most are off-screen; the FPS
            // test (FLO=1) compares against FLO_DISABLE_CULLING=1.
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.7, 0.5, 0.3),
                ..default()
            });
            for gx in -16i32..16 {
                for gz in -16i32..16 {
                    // Slightly different size → a distinct Mesh asset each.
                    let s = 0.9 + (gx.rem_euclid(5) + gz.rem_euclid(5)) as f32 * 0.01;
                    commands.spawn((
                        Mesh3d(meshes.add(Cuboid::new(s, s, s))),
                        MeshMaterial3d(mat.clone()),
                        Transform::from_xyz(gx as f32 * 1.5, 0.5, gz as f32 * 1.5),
                    ));
                }
            }
        }
        "mutate" => {
            // Solid-red 4×4 texture, mutated to green at runtime. MAIN_WORLD
            // keeps CPU data so the Bevy reference can mutate it too.
            let img = images.add(Image::new(
                Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                vec![220, 40, 40, 255].repeat(16),
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            ));
            let mesh = meshes.add(Cuboid::default());
            commands.spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color_texture: Some(img.clone()),
                    ..default()
                })),
                Transform::from_xyz(0.0, 0.6, 0.0),
            ));
            commands.insert_resource(Mutable {
                image: img,
                mesh,
                done: false,
                tick: 0,
            });
        }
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
