use flo::prelude::*;
use flo::fps_logger::FpsLogger;
use flo::gltf_loader::GltfData;
use rand::Rng;

fn main() {
    App::new()
        .add_plugins(FloPlugin::default())
        .add_systems(PostStartup, setup_renderer)
        .add_systems(Update, render_frame)
        .run();
}

struct FloContext {
    renderer: FloRenderer,
    fps_logger: FpsLogger,
}

fn setup_renderer(world: &mut World) {
    let backend = world.resource::<FloConfig>().backend;

    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (handle_wrapper, window) = q.single(world).expect("primary window");
        println!("Window size: {:?}x{:?}", window.width(), window.height());
        (
            handle_wrapper.clone(),
            window.physical_width().max(1),
            window.physical_height().max(1),
        )
    };

    let mut rng = rand::thread_rng();
    let mut instance_positions = Vec::with_capacity(1000);
    for _ in 0..1000 {
        instance_positions.push([
            rng.gen_range(-10.0..10.0),
            rng.gen_range(-7.0..7.0),
            rng.gen_range(-5.0..5.0),
        ]);
    }
    println!("Generated {} random positions", instance_positions.len());

    let gltf_data =
        GltfData::load_from_file("assets/red_grapes_wjbgdiz_low.glb").expect("load GLB");
    let texture = gltf_data.texture_data.as_ref();

    let renderer = FloRenderer::new_textured_instanced(
        backend,
        &handle,
        &gltf_data.mesh_data,
        texture,
        &instance_positions,
        width,
        height,
        false, // CW (matches previous grapes_1000 example)
    )
    .expect("create Flo instanced renderer");

    world.insert_non_send(FloContext {
        renderer,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: NonSendMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    ctx.renderer.render_frame_instanced();
}
