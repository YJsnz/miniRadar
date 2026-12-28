"""对应点成对管理及撤销操作。"""


class PointManager:
    def __init__(self) -> None:
        self.pairs: list[dict] = []
        self.validation_pairs: list[dict] = []
        self.pending_image: tuple[float, float] | None = None
        self.mode = "calibration"

    def select_image(self, point) -> None:
        self.pending_image = (float(point[0]), float(point[1]))

    def select_world(self, point) -> dict | None:
        if self.pending_image is None:
            return None
        pair = {
            "image_px": list(self.pending_image),
            "world_xy_m": [float(point[0]), float(point[1])],
        }
        target = (
            self.validation_pairs
            if self.mode == "validation"
            else self.pairs
        )
        target.append(pair)
        self.pending_image = None
        return pair

    def undo(self) -> None:
        target = (
            self.validation_pairs
            if self.mode == "validation"
            else self.pairs
        )
        if target:
            target.pop()
        elif self.pending_image is not None:
            self.pending_image = None

    def reset(self) -> None:
        self.pairs.clear()
        self.validation_pairs.clear()
        self.pending_image = None
        self.mode = "calibration"

    def toggle_mode(self) -> str:
        if self.mode == "calibration":
            if len(self.pairs) < 4:
                return self.mode
            self.mode = "validation"
        else:
            self.mode = "calibration"
        self.pending_image = None
        return self.mode
