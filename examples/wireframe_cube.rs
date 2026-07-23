use flo::prelude::*;
use flo::fps_logger::FpsLogger;
use flo::mesh::{MeshData, Vertex};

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
        let (h, w) = q.single(world).expect("primary window");
        (
            h.clone(),
            w.physical_width().max(1),
            w.physical_height().max(1),
        )
    };

    let (vertices, indices) = create_wireframe_cube_mesh();
    let triangle_mesh = convert_lines_to_triangles(&vertices, &indices);
    let mesh_data = create_mesh_data_from_triangles(&triangle_mesh.0, &triangle_mesh.1);

    let renderer = FloRenderer::new_from_mesh_data(backend, &handle, &mesh_data, width, height)
        .expect("wireframe renderer");

    world.insert_non_send(FloContext {
        renderer,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: NonSendMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    ctx.renderer.render_frame();
}

fn create_mesh_data_from_triangles(vertices: &[f32], indices: &[u32]) -> MeshData {
    let mut mesh_vertices = Vec::new();
    for i in (0..vertices.len()).step_by(3) {
        mesh_vertices.push(Vertex::with_color(
            [vertices[i], vertices[i + 1], vertices[i + 2]],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.5, 1.0, 1.0],
        ));
    }
    MeshData::new(mesh_vertices, indices.to_vec())
}

fn create_wireframe_cube_mesh() -> (Vec<f32>, Vec<u32>) {
    let h = 1.0_f32;
    let vertices = vec![
        -h, -h, -h, h, -h, -h, h, h, -h, -h, h, -h, -h, -h, h, h, -h, h, h, h, h, -h, h, h,
    ];
    let indices = vec![
        0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7,
    ];
    (vertices, indices)
}

fn convert_lines_to_triangles(vertices: &[f32], indices: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut out_v = Vec::new();
    let mut out_i = Vec::new();
    let thickness = 0.02_f32;
    let mut vi = 0u32;
    for edge in indices.chunks(2) {
        if edge.len() < 2 {
            continue;
        }
        let i0 = edge[0] as usize * 3;
        let i1 = edge[1] as usize * 3;
        let a = [vertices[i0], vertices[i0 + 1], vertices[i0 + 2]];
        let b = [vertices[i1], vertices[i1 + 1], vertices[i1 + 2]];
        let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-6);
        let n = [-dir[1] / len * thickness, dir[0] / len * thickness, 0.0];
        let p0 = [a[0] - n[0], a[1] - n[1], a[2] - n[2]];
        let p1 = [a[0] + n[0], a[1] + n[1], a[2] + n[2]];
        let p2 = [b[0] + n[0], b[1] + n[1], b[2] + n[2]];
        let p3 = [b[0] - n[0], b[1] - n[1], b[2] - n[2]];
        for p in [p0, p1, p2, p3] {
            out_v.extend_from_slice(&p);
        }
        out_i.extend_from_slice(&[vi, vi + 1, vi + 2, vi, vi + 2, vi + 3]);
        vi += 4;
    }
    (out_v, out_i)
}
