//! Skinned mannequin — dual backend via direct GLB load (no Bevy asset pipeline).

const SHOW_MULTIPLE: bool = true;

use flo::prelude::*;
use flo::fps_logger::FpsLogger;
use flo::scene::skinned_loader::{animate_joints_procedural, load_skinned_glb};

fn main() {
    App::new()
        .add_plugins(FloPlugin {
            backend: BackendPreference::Auto,
            window: FloWindowConfig {
                width: 800.0,
                height: 600.0,
                title: "Mannequin Animation (Flo)".into(),
            },
        })
        .add_systems(PostStartup, setup_renderer)
        .add_systems(Update, render_frame)
        .run();
}

struct FloContext {
    renderer: FloRenderer,
    joints: Vec<bevy::math::Mat4>,
    fps_logger: FpsLogger,
}

fn setup_renderer(world: &mut World) {
    let backend = world.resource::<FloConfig>().backend;
    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (h, w) = q.single(world).expect("primary window");
        (
            h.clone(),
            w.physical_width().max(1),
            w.physical_height().max(1),
        )
    };

    let mesh = load_skinned_glb("assets/mannequin.glb").expect("load mannequin.glb");
    let joints = mesh.joint_matrices.clone();

    let positions: Vec<[f32; 3]> = if SHOW_MULTIPLE {
        vec![
            [-2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let kind = flo::resolve_backend(backend).expect("backend");
    let renderer = match kind {
        flo::BackendKind::OpenGl => {
            FloRenderer::new_skinned(
                BackendPreference::OpenGl,
                &handle,
                &mesh,
                &positions,
                width,
                height,
            )
            .expect("opengl skinned")
            .0
        }
        flo::BackendKind::Vulkan => {
            // Full Vulkan multi-mesh skinned path via existing constructors.
            use flo::mesh::{MeshData, Vertex};
            use flo::vulkan_renderer_unified::VulkanRenderer;
            let stub = MeshData {
                vertices: vec![Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                }],
                indices: vec![0],
            };
            let mut vk = VulkanRenderer::new_from_mesh_data(
                &handle,
                "shaders/mesh.vert.spv",
                "shaders/mesh.frag.spv",
                &stub,
                1,
            )
            .expect("vk base");
            if SHOW_MULTIPLE {
                vk.add_skinned_pipeline(
                    "skinned_instanced",
                    "shaders/skinned_instanced.vert.spv",
                    "shaders/mesh.frag.spv",
                    true,
                )
                .expect("skinned pipeline");
                vk.add_skinned_mesh_instanced(
                    &mesh,
                    &positions,
                    Some("skinned_instanced".into()),
                )
                .expect("add skinned");
            } else {
                vk.add_skinned_pipeline(
                    "skinned",
                    "shaders/skinned_full.vert.spv",
                    "shaders/mesh.frag.spv",
                    false,
                )
                .expect("skinned pipeline");
                vk.add_skinned_mesh_instanced(&mesh, &[[0.0, 0.0, 0.0]], Some("skinned".into()))
                    .expect("add skinned");
            }
            FloRenderer::Vulkan(vk)
        }
    };

    println!("Mannequin ready (backend={kind}, instances={})", positions.len());
    world.insert_non_send(FloContext {
        renderer,
        joints,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: NonSendMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    animate_joints_procedural(&mut ctx.joints, time.elapsed_secs());
    let joints = ctx.joints.clone();
    let view = bevy::math::Mat4::look_at_rh(
        bevy::math::Vec3::new(1.0, 0.5, 5.0),
        bevy::math::Vec3::new(0.0, 1.0, 0.0),
        bevy::math::Vec3::NEG_Y,
    );
    let proj =
        bevy::math::Mat4::perspective_rh(60.0_f32.to_radians(), 800.0 / 600.0, 0.1, 1000.0);

    match &mut ctx.renderer {
        #[cfg(feature = "vulkan")]
        FloRenderer::Vulkan(vk) => {
            vk.update_mesh_joint_matrices(0, &joints);
            vk.render_frame_with_camera_multi(view, proj);
        }
        #[cfg(feature = "opengl")]
        FloRenderer::OpenGl(gl) => {
            gl.update_skinned_joints(&joints);
            gl.render_frame_with_camera_multi(view, proj);
        }
    }
}
