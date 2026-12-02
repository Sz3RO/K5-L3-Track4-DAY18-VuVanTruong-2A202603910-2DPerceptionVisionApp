"""Đánh dấu mốc va chạm bằng tay từ video (nhãn sự kiện ground truth).

Ground truth này được ghi bởi bạn khi xem video, KHÔNG lấy từ output model.

Phím:
    space : play / tạm dừng
    e     : đánh dấu thời điểm hiện tại là một va chạm
    d     : xoá mốc vừa thêm
    q     : thoát

Nếu môi trường không mở được cửa sổ OpenCV, bạn có thể mở data/events.csv
và ghi tay các dòng: video,event_t_sec,event_type
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from common import DATA, append_csv_row

FIELDS = ["video", "event_t_sec", "event_type"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="Đường dẫn tới clip trong data/videos/")
    p.add_argument("--out", default=str(DATA / "events.csv"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        print(f"Không tìm thấy {video}")
        return 1

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    marked: list[float] = []
    paused = True
    print(f"Đang mở {video.name} (fps={fps:.2f}). space=play/pause, e=mark, d=xoá, q=thoát")

    while True:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        view = frame.copy()
        cv2.putText(view, f"t={pos:.2f}s  marks={len(marked)}  [space/e/d/q]",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for m in marked:
            if abs(m - pos) < 0.25:
                cv2.putText(view, "COLLISION", (12, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 3)
        try:
            cv2.imshow("annotate", view)
        except cv2.error:
            print("Không mở được cửa sổ OpenCV. Hãy ghi tay vào data/events.csv thay vì dùng tool này.")
            cap.release()
            return 1

        key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key == ord("e"):
            marked.append(pos)
            print(f"Đã đánh dấu {pos:.2f}s")
        elif key == ord("d") and marked:
            print(f"Đã xoá {marked.pop():.2f}s")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    for t in marked:
        append_csv_row(Path(args.out), {
            "video": video.name,
            "event_t_sec": f"{t:.3f}",
            "event_type": "collision",
        }, FIELDS)
    print(f"Đã ghi {len(marked)} mốc vào {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
