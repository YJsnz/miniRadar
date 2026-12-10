"""对应点成对管理及撤销操作。"""


class PointManager:
    def __init__(self) -> None:
        self.pairs: list[dict] = []
        self.pending_image: tuple[float, float] | None = None

    def select_image(self, point) -> None:
        self.pending_image = (float(point[0]), float(point[1]))

    def select_world(self, point) -> dict | None:
        if self.pending_image is None:
            return None
        pair = {
            "image_px": list(self.pending_image),
            "world_xy_m": [float(point[0]), float(point[1])],
        }
        self.pairs.append(pair)
        self.pending_image = None
        return pair

    def undo(self) -> None:
        if self.pairs:
            self.pairs.pop()

    def reset(self) -> None:
        self.pairs.clear()
        self.pending_image = None
