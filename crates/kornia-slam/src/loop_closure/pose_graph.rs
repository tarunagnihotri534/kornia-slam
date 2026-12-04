use kornia_3d::pgo::PgoEdge;
use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use thiserror::Error;

/// Configuration for pose-graph optimization.
#[derive(Debug, Clone)]
pub struct PgoConfig {
    pub loop_edge_weight: f32,
    pub max_iterations: usize,
    pub cost_tolerance: f32,
    pub gradient_tolerance: f32,
    pub initial_lambda: f32,
}

impl Default for PgoConfig {
    fn default() -> Self {
        Self {
            loop_edge_weight: 0.5,
            max_iterations: 30,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
            initial_lambda: 1e-3,
        }
    }
}

/// Runtime inertial frame needed by gravity-preserving PGO.
#[derive(Debug, Clone, Copy)]
pub struct InertialPgoContext {
    pub gravity_world: Vec3F64,
}

/// Pose snapshot and optimized poses required for safe live-map writeback.
#[derive(Debug, Clone)]
pub struct PgoResult {
    pub keyframe_indices: Vec<usize>,
    pub original_poses: Vec<Pose3d>,
    pub optimized_poses: Vec<Pose3d>,
    pub iterations: usize,
    pub usable: bool,
    /// Why the solve is not usable, set exactly when `usable` is false.
    pub unusable_reason: Option<String>,
    /// Usable although it stopped at the iteration cap.
    pub capped: bool,
}

/// Why a finished solve must not be written back, or `None` when it may: it converged, its costs
/// are finite, gravity kept its direction (within 1e-4 rad), the cost fell and the new loop's
/// residual did not grow. A solve stopped at `max_iterations` counts as converged when its cost
/// and the new loop's residual both fell.
pub(super) fn unusable_reason(
    converged: bool,
    iterations: usize,
    max_iterations: usize,
    (cost_before, cost_after): (f64, f64),
    (loop_before, loop_after): (f64, f64),
    gravity_error_rad: Option<f64>,
) -> Option<String> {
    let mut reasons = Vec::new();
    // The f32 solve reaches its optimum in a few iterations, then trades about 1e-5 relative cost
    // noise against the 1e-6 stop rule until the cap; such a stop is not divergence.
    let capped_improved =
        iterations >= max_iterations && cost_after < cost_before && loop_after < loop_before;
    if !converged && !capped_improved {
        reasons.push(format!("not converged after {iterations} iterations"));
    }
    if ![cost_before, cost_after, loop_before, loop_after]
        .into_iter()
        .all(f64::is_finite)
    {
        reasons.push("non-finite cost or loop residual".to_string());
    }
    if let Some(error) = gravity_error_rad
        && !(error.is_finite() && error <= 1e-4)
    {
        reasons.push(format!("gravity moved by {error:.2e} rad"));
    }
    if cost_after >= cost_before {
        reasons.push(format!(
            "cost did not fall ({cost_before:.4e} -> {cost_after:.4e})"
        ));
    }
    if loop_after > loop_before {
        reasons.push(format!(
            "loop residual grew ({loop_before:.4} -> {loop_after:.4})"
        ));
    }
    (!reasons.is_empty()).then(|| format!("unusable solve: {}", reasons.join("; ")))
}

/// Pose-graph construction or solve failure.
#[derive(Debug, Error)]
pub enum PgoError {
    #[error("pose graph needs at least two keyframes")]
    TooFewKeyframes,
    #[error("loop edge references a keyframe outside the map snapshot")]
    MissingLoopKeyframe,
    #[error("pose graph optimization failed: {0}")]
    Solver(String),
}

/// Serializes a pose graph (poses, edges, optional gravity) to a plain-text dump file.
///
/// Rotation matrices are serialized in column-major order (`to_cols_array()`), matching `from_cols_array`.
/// Creates files with `create_new(true)` to atomically allocate sequential indices (`pgo_dump_{n}.txt`)
/// without overwriting dumps from previous runs.
pub(crate) fn dump_pose_graph(
    dir: &std::path::Path,
    poses: &[Pose3d],
    edges: &[PgoEdge],
    gravity: Option<Vec3F64>,
) -> std::io::Result<std::path::PathBuf> {
    static DUMP_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::fs::create_dir_all(dir)?;
    let mut out = String::new();
    out.push_str("# kornia-pgo-dump v1\n");
    if let Some(gravity) = gravity {
        out.push_str(&format!(
            "GRAVITY {} {} {}\n",
            gravity.x, gravity.y, gravity.z
        ));
    }
    for (node, pose) in poses.iter().enumerate() {
        let c = pose.rotation.to_cols_array();
        out.push_str(&format!(
            "POSE {node} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
            c[8],
            pose.translation.x,
            pose.translation.y,
            pose.translation.z,
        ));
    }
    for edge in edges {
        let c = edge.t_ab_meas.r.matrix().to_cols_array();
        out.push_str(&format!(
            "EDGE {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            edge.pose_a,
            edge.pose_b,
            edge.weight,
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
            c[8],
            edge.t_ab_meas.t.x,
            edge.t_ab_meas.t.y,
            edge.t_ab_meas.t.z,
        ));
    }
    let mut index = DUMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    loop {
        let path = dir.join(format!("pgo_dump_{index}.txt"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                use std::io::Write;
                file.write_all(out.as_bytes())?;
                return Ok(path);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                index = DUMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Err(err) => return Err(err),
        }
    }
}
pub(super) fn max_gravity_alignment_error(
    original_poses: &[Pose3d],
    optimized_poses: &[Pose3d],
    gravity_world: Vec3F64,
) -> f64 {
    let gravity_axis = gravity_world.normalize();
    original_poses
        .iter()
        .zip(optimized_poses)
        .map(|(before, after)| {
            let before_camera = (before.rotation * gravity_axis).normalize();
            let after_camera = (after.rotation * gravity_axis).normalize();
            before_camera.dot(after_camera).clamp(-1.0, 1.0).acos()
        })
        .fold(0.0, f64::max)
}
