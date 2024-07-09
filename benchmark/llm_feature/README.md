
```python
metadata keys: dict_keys(['img_shape', 'polygon_ids', 'direction_vectors', 'velocities', 'corner_ids', 'sraf_forbidden', 'epe_points', 'epe_types', 'seg_types', 'vertices_fixed_list', 'vertices_types', 'center_epe_points', 'center_epe_types', 'iccad13_epes', 'iccad13_epe_types', 'max_action', 'original_vertices', 'action_mask'])
```




Trained data

`/Users/guojinc/intern/github/figures/ICCAD24DiffOPC/tmp/iccad13/diffopc-rl/dppo/results_0608_iccad13/outputs`




epe_point dict

```json
"epe_points": [
        {
            "id": 1,
            "case_id": 4,
            "feature": {
                "start": [
                    610,
                    1024
                ],
                "end": [
                    610,
                    1056
                ],
                "original_mp": [
                    610,
                    1040
                ],
                "mp_velocity": [
                    -1,
                    0
                ],
                "types": "CV",
                "close_vel_dir_has_polygon": true,
                "far_vel_dir_has_polygon": true,
                "near_jog": true,
                "long_line_end": true,
                "line_end_face_poly": true,
                "on_strat_corner_seg": true,
                "on_end_corner_seg": true,
            },
            "result": {
                "optimized_mp": [
                    597,
                    1040
                ],
                "opt_velocity": [
                    -1,
                    0
                ],
                "opt_distance": 5
            }
        }
],
"seg_points" : [

]
```
