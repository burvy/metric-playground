//! The Bevy side of the inside view: one custom material whose vertex shader warps R^4 points
//! (see `inside.wesl`), and the conversion from [`MeshData`] to a Bevy mesh.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
        VertexFormat,
    },
    shader::ShaderRef,
};

use super::world::MeshData;

/// A vertex's point in R^4 (on the unit sphere, the hyperboloid, or the w = 1 slice).
pub const ATTRIBUTE_POINT4: MeshVertexAttribute =
    MeshVertexAttribute::new("Point4", 915_000_001, VertexFormat::Float32x4);
/// A tangent vector at that point: the surface normal.
pub const ATTRIBUTE_NORMAL4: MeshVertexAttribute =
    MeshVertexAttribute::new("Normal4", 915_000_002, VertexFormat::Float32x4);

const SHADER: &str = "embedded://app/inside/inside.wesl";

/// The shader's uniform. Field order and types must match `InsideUniform` in `inside.wesl`.
#[derive(Clone, Copy, Debug, Default, ShaderType)]
pub struct InsideUniform {
    /// Bevy's perspective matrix (infinite reverse-Z), copied from the camera each frame.
    pub clip_from_view: Mat4,
    /// Camera^-1 (* the object's placement), computed in f64 and rounded once.
    pub view_from_model: Mat4,
    /// x: curvature k, y: 1 in the S3 antipodal pass, z: fog distance, w: headlight reach.
    pub params: Vec4,
    /// rgb: sky / fog colour (linear), a: ambient light.
    pub sky: Vec4,
}

/// DOC: the material for anything drawn in the curved world. There are only two of them, the
/// normal pass and (in S3) the antipodal pass, shared by every mesh; colours live in the
/// vertices. So the per-frame camera update touches two small uniforms, however big the world.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
pub struct InsideMaterial {
    #[uniform(0)]
    pub u: InsideUniform,
}

impl Material for InsideMaterial {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    /// Our own vertex layout (R^4 point, R^4 normal, colour) instead of Bevy's xyz position.
    /// DOC: culling is off: the antipodal pass is a point reflection, which flips every
    /// triangle's winding, and in S3 the floor is seen from both sides anyway.
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            ATTRIBUTE_POINT4.at_shader_location(0),
            ATTRIBUTE_NORMAL4.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Turns plain vertex data into a Bevy mesh with the inside view's attributes. There is no
/// `ATTRIBUTE_POSITION`: nothing in Bevy reads it once frustum culling is off.
pub fn to_mesh(data: MeshData) -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(ATTRIBUTE_POINT4, data.points)
    .with_inserted_attribute(ATTRIBUTE_NORMAL4, data.normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, data.colors)
    .with_inserted_indices(Indices::U32(data.indices))
}
