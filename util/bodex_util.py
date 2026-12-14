import torch
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from bodex.geom.sdf.world import WorldConfig
from bodex.util_file import load_yaml, load_json, get_configs_path


class GraspSynthesizer:
    """Synthesize right XHand grasps in BODex joint order."""

    def __init__(self, num_grasp=500):
        config_path = 'manip/sim_xhand_sim2real/fc_right.yml'
        self.manip_config_data = load_yaml(f'{get_configs_path()}/{config_path}')
        self.manip_config_data['seed_num'] = num_grasp
        self.grasp_solver = None

    def synthesize_grasp(self, object_path, object_pose, object_scale, *, archive_path=None,
                         return_grasp_error=False):
        """Return (grasp, hand, keyframe, pose+q) and optional aligned contact errors."""
        from bodex.wrap.reacher.grasp_solver import GraspSolver, GraspSolverConfig

        object_pose = np.array(object_pose)
        object_pos = object_pose[:3].copy()
        object_pose[:3] = 0.0
        object_pose = object_pose.tolist()
        obj_code = object_path.split('/')[-1]
        full_path = f'{object_path}/mesh/simplified.obj'
        manip_name = f"{obj_code}_scale{str(int(object_scale * 100)).zfill(3)}"

        json_data = load_json(f'{object_path}/info/simplified.json')
        rotation = R.from_quat(object_pose[3:], scalar_first=True).as_matrix()
        center = object_pose[:3] + (rotation @ json_data['gravity_center']) * object_scale
        gravity_center = torch.from_numpy(np.array([center], dtype=np.float64))
        obb_length = torch.tensor([object_scale * np.linalg.norm(json_data['obb']) / 2], dtype=torch.float64)

        # Place the top of the table at the bottom of the rotated, scaled object.
        mesh_transform = np.eye(4)
        mesh_transform[:3, :3] = rotation
        object_mesh = trimesh.load(full_path)
        object_mesh.apply_transform(mesh_transform)
        object_mesh.apply_scale(float(object_scale))
        table_dims = [2.0, 2.0, 0.2]
        table_z = object_mesh.bounds[0][2] - table_dims[2] / 2
        world_cfg = {
            'cuboid': {'table': {'dims': table_dims, 'pose': [0.0, 0.0, table_z, 1.0, 0.0, 0.0, 0.0]}},
            'mesh': {manip_name: {
                'scale': object_scale, 'pose': object_pose, 'file_path': full_path,
                'urdf_path': f'{object_path}/urdf/coacd.urdf',
            }},
        }

        if self.grasp_solver is None:
            grasp_config = GraspSolverConfig.load_from_robot_config(
                world_model=[world_cfg],
                manip_name_list=[manip_name],
                manip_config_data=self.manip_config_data,
                obj_gravity_center=gravity_center,
                obj_obb_length=obb_length,
                use_cuda_graph=False,
                store_debug=False,
            )
            self.grasp_solver = GraspSolver(grasp_config)
        else:
            self.grasp_solver.update_world([WorldConfig.from_dict(world_cfg)], gravity_center, obb_length, [manip_name])

        result = self.grasp_solver.solve_batch_env(return_seeds=self.grasp_solver.num_seeds)

        solution = result.solution
        grasp = solution[..., 1, :]
        squeeze_q = grasp[..., 7:] + (grasp[..., 7:] - solution[..., 0, 7:])
        squeeze = torch.cat([grasp[..., :7], squeeze_q], dim=-1)
        keyframes = torch.cat([solution, squeeze.unsqueeze(-2)], dim=-2)
        # Restore the world translation before narrowing to the output dtype.
        grasp_pose = keyframes[0].cpu().numpy().astype(np.float64)
        grasp_pose[..., :3] += object_pos
        grasp_pose = grasp_pose.astype(np.float32)

        nan_mask = np.isnan(grasp_pose).any(axis=(1, 2))
        if np.sum(nan_mask) > 0:
            print(f"[INFO] Dropping {np.sum(nan_mask)} nan grasps.")
        valid = ~nan_mask
        if archive_path is not None or return_grasp_error:
            grasp_error = result.grasp_error[0].detach().cpu().numpy()[valid]
        if archive_path is not None:
            np.savez_compressed(
                archive_path,
                source_index=np.flatnonzero(valid),
                grasp_error=grasp_error,
                contact_point=result.contact_point[0].detach().cpu().numpy()[valid],
                solution=result.solution[0].detach().cpu().numpy()[valid],
            )

        poses = grasp_pose[valid, None]
        if return_grasp_error:
            return poses, grasp_error
        return poses
