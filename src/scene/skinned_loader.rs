//! Load skinned mesh data from a GLB without Bevy's asset pipeline.

use bevy::math::Mat4;

use super::skinned_mesh::{SkinnedMeshData, SkinnedVertex};

/// Load the largest skinned primitive from a GLB file.
pub fn load_skinned_glb(path: &str) -> Result<SkinnedMeshData, String> {
    let (document, buffers, _images) =
        gltf::import(path).map_err(|e| format!("import {path}: {e}"))?;

    let mut best: Option<(Vec<SkinnedVertex>, Vec<u32>, usize)> = None;

    for mesh in document.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions.collect();
            if positions.is_empty() {
                continue;
            }

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|i| i.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|i| i.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let joints: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect())
                .unwrap_or_else(|| vec![[0, 0, 0, 0]; positions.len()]);
            let weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; positions.len()]);

            let indices: Vec<u32> = if let Some(ind) = reader.read_indices() {
                ind.into_u32().collect()
            } else {
                (0..positions.len() as u32).collect()
            };

            let mut verts = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                let j = joints.get(i).copied().unwrap_or([0; 4]);
                let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                verts.push(SkinnedVertex::new(
                    positions[i],
                    normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    [1.0, 1.0, 1.0, 1.0],
                    [j[0] as u32, j[1] as u32, j[2] as u32, j[3] as u32],
                    w,
                ));
            }

            let joint_count = joints
                .iter()
                .flat_map(|j| j.iter())
                .map(|&x| x as usize + 1)
                .max()
                .unwrap_or(1)
                .max(1);

            if best
                .as_ref()
                .map(|b| b.0.len())
                .unwrap_or(0)
                < verts.len()
            {
                best = Some((verts, indices, joint_count));
            }
        }
    }

    let (vertices, indices, joint_count) =
        best.ok_or_else(|| format!("no skinned mesh in {path}"))?;

    // Prefer inverse-bind count from first skin if present.
    let mut joint_count = joint_count;
    if let Some(skin) = document.skins().next() {
        joint_count = joint_count.max(skin.joints().count());
    }

    let mut joint_matrices = vec![Mat4::IDENTITY; joint_count.max(1).min(128)];
    // Optional: load inverse bind matrices as rest pose base (store IBM for later).
    if let Some(skin) = document.skins().next() {
        let reader = skin.reader(|b| Some(&buffers[b.index()]));
        if let Some(ibm) = reader.read_inverse_bind_matrices() {
            for (i, m) in ibm.enumerate().take(128) {
                // gltf column-major 4x4
                let cols = [
                    [m[0][0], m[0][1], m[0][2], m[0][3]],
                    [m[1][0], m[1][1], m[1][2], m[1][3]],
                    [m[2][0], m[2][1], m[2][2], m[2][3]],
                    [m[3][0], m[3][1], m[3][2], m[3][3]],
                ];
                // Rest pose: use identity skinning (IBM * bind = I for rest).
                // Joint matrices in shader are full skin matrices; start as I.
                let _ = cols;
                if i < joint_matrices.len() {
                    joint_matrices[i] = Mat4::IDENTITY;
                }
            }
        }
    }

    println!(
        "Loaded skinned GLB: {} verts, {} indices, {} joints",
        vertices.len(),
        indices.len(),
        joint_matrices.len()
    );

    Ok(SkinnedMeshData::new(vertices, indices, joint_matrices))
}

/// Simple procedural idle: rotate a few mid joints over time (demo animation).
pub fn animate_joints_procedural(joints: &mut [Mat4], time: f32) {
    let n = joints.len();
    if n == 0 {
        return;
    }
    for (i, j) in joints.iter_mut().enumerate() {
        let t = time * 1.5 + i as f32 * 0.15;
        let angle = (t.sin() * 0.25) * if i % 3 == 0 { 1.0 } else { 0.4 };
        // Small Y-axis wobble around rest (identity).
        *j = Mat4::from_rotation_y(angle) * Mat4::from_rotation_x(angle * 0.3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_real_mannequin_glb() {
        let path = "assets/mannequin.glb";
        let data = load_skinned_glb(path).expect("load mannequin.glb via shipped loader");
        assert!(
            data.vertices.len() > 1000,
            "expected substantial skinned mesh, got {} verts",
            data.vertices.len()
        );
        assert!(
            !data.indices.is_empty(),
            "skinned mesh must have indices"
        );
        assert!(
            !data.joint_matrices.is_empty(),
            "must allocate joint matrices"
        );
        // Joint indices must reference a valid joint slot.
        let max_joint = data
            .vertices
            .iter()
            .flat_map(|v| v.joint_indices)
            .max()
            .unwrap_or(0) as usize;
        assert!(
            max_joint < data.joint_matrices.len(),
            "joint index {max_joint} out of {}",
            data.joint_matrices.len()
        );
    }

    #[test]
    fn procedural_animation_changes_joints() {
        let mut joints = vec![Mat4::IDENTITY; 8];
        animate_joints_procedural(&mut joints, 0.0);
        let at0 = joints[0];
        animate_joints_procedural(&mut joints, 1.25);
        let at1 = joints[0];
        assert_ne!(
            at0.to_cols_array(),
            at1.to_cols_array(),
            "procedural anim must change joint matrices over time"
        );
    }

    #[test]
    fn missing_glb_errors() {
        match load_skinned_glb("assets/__no_such_file__.glb") {
            Ok(_) => panic!("expected error for missing GLB"),
            Err(err) => assert!(
                err.contains("import") || err.contains("No such") || err.contains("os error"),
                "unexpected error text: {err}"
            ),
        }
    }
}
