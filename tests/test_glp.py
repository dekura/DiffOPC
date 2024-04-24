import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.loaders.glp_seg import Design

mask_file = "./benchmark/ICCAD2013_large/M1_test10.glp"

design = Design(mask_file, down=1)

# print(design._polygons)


def check_vh(edge):
    if edge[0] == 0:
        return True
    elif edge[1] == 0:
        return True
    else:
        return False


for pidx, poly in enumerate(design._polygons):
    poly.append(poly[0])
    poly = torch.tensor(poly)
    edges = poly[1:] - poly[:-1]
    for idx, vertice in enumerate(poly):
        # print(f"Vertice[{idx}] {vertice}")
        pass
        # direction =
    for idx, edge in enumerate(edges):
        # print(f"Edge[{idx}] {edge}")
        # check_vh(edge)
        if not check_vh(edge):
            print("=====================================")
            print(f"Poly[{pidx}] is not v or h: {poly}")
            print(f"Edge[{idx}] is not v or h: {edge}")
            print(f"vetrices: {poly[idx+1]} - {poly[idx]}")
            assert torch.equal((poly[idx + 1] - poly[idx]), edge)
            print(f"\n{' '.join([str(i.item()) for i in (poly[idx+1])])}")
            print("=====================================")
