"""
Differences vs. VPT implementation
(https://github.com/openai/Video-Pre-Training/blob/main/data_loader.py):
1. We save the metadata and write it to a gzipped file
2. We precompute events derived from changes in player stats and save them to a CSV file
3. We change composite_images_with_alpha to do nothing if any of x, y are negative
instead of throwing an error.
4. We (partially) fix scaling of cursor positions with resolution so that the cursor
is (more often) drawn in the correct position for non-720p recordings.
5. We save hotbar changes from the mouse wheel as scrollUp and scrollDown actions

Note: The 'sprint' action is not logged if the player sprints by double-tapping forward
(usually triggers if player presses forward twice within 7 ticks).
"""

import csv
import gzip
import json
import logging
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter, Retry

log = logging.getLogger(__name__)

CURSOR_FILE = Path(__file__).parent / "assets/mouse_cursor_white_16x16.png"
assert CURSOR_FILE.exists()

cursor_image = np.array(Image.open(CURSOR_FILE))
cursor_image = cursor_image[:16, :16, :]
cursor_alpha = cursor_image[:, :, 3:] / 255.0
cursor_image = cursor_image[:, :, :3]

KEYBOARD_BUTTON_MAPPING = {
    "key.keyboard.escape": "ESC",
    "key.keyboard.s": "back",
    "key.keyboard.q": "drop",
    "key.keyboard.w": "forward",
    "key.keyboard.1": "hotbar.1",
    "key.keyboard.2": "hotbar.2",
    "key.keyboard.3": "hotbar.3",
    "key.keyboard.4": "hotbar.4",
    "key.keyboard.5": "hotbar.5",
    "key.keyboard.6": "hotbar.6",
    "key.keyboard.7": "hotbar.7",
    "key.keyboard.8": "hotbar.8",
    "key.keyboard.9": "hotbar.9",
    "key.keyboard.e": "inventory",
    "key.keyboard.space": "jump",
    "key.keyboard.a": "left",
    "key.keyboard.d": "right",
    "key.keyboard.left.shift": "sneak",
    "key.keyboard.left.control": "sprint",
    "key.keyboard.f": "swapHands",
}


CAMERA_SCALER = 360.0 / 2400.0

index_files = {
    "c06": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_6xx_Jun_29.json",
    "c07": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_7xx_Apr_6.json",
    "c08": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_8xx_Jun_29.json",
    "c09": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_9xx_Jun_29.json",
    "c10": "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_10xx_Jun_29.json",
}


class EpisodeData:
    def __init__(self, dirpath, relpath, null_action_exclude_threshold: int = 1):
        self.dirpath: Path = dirpath
        self.relpath = relpath
        self.null_action_exclude_threshold = null_action_exclude_threshold
        self.filepaths: dict[str, Path] = dict(
            metadata=dirpath / "raw_metadata.jsonl.gz",
            options=dirpath / "options.json",
            raw_frames=dirpath / "raw_frames.mp4",
            frames=dirpath / "frames.mp4",
            actions=dirpath / "actions.jsonl",
            events=dirpath / "events.csv",
            info=dirpath / "info.json",
        )
        self.metadata = None
        self.actions = None

    def download_successful(self):
        return self.filepaths["metadata"].exists() and self.filepaths["raw_frames"].exists()

    def is_complete(self):
        return (
            all(
                filepath.exists()
                for name, filepath in self.filepaths.items()
                if name != "raw_frames"
            )
            and not self.filepaths["raw_frames"].exists()
        )

    def load_metadata(self):
        if self.metadata is None or self.actions is None:
            with gzip.open(self.filepaths["metadata"], "r") as f:
                self.metadata = [json.loads(line) for line in f]
            self.postprocess()

    def postprocess(self):
        assert self.metadata is not None

        *contractor_alias, session_id, date, time_ = Path(self.relpath).stem.split("-")
        info: dict[str, Any] = {
            "contractor_alias": "-".join(contractor_alias),
            "session_id": session_id,
            "date": date,
            "time": time_,
        }

        attack_is_stuck = False
        prev_data = None
        prev_action = None
        self.actions = []
        events = []
        t_filtered = 0
        n_null_actions = 0
        for t, step_data in enumerate(self.metadata):
            if t == 0:
                # Check if attack will be stuck down
                if step_data["mouse"]["newButtons"] == [0]:
                    attack_is_stuck = True
            elif attack_is_stuck and 0 in step_data["mouse"]["newButtons"]:
                attack_is_stuck = False
            # If still stuck, remove the action
            if attack_is_stuck:
                step_data["mouse"]["buttons"] = [
                    button for button in step_data["mouse"]["buttons"] if button != 0
                ]

            env_action: dict[str, int | list[float]] = {}
            is_null_action = True
            for key in step_data["keyboard"]["keys"]:
                if key in KEYBOARD_BUTTON_MAPPING:
                    env_action[KEYBOARD_BUTTON_MAPPING[key]] = 1
                    is_null_action = False

            if step_data["mouse"]["dx"] != 0.0 or step_data["mouse"]["dy"] != 0.0:
                is_null_action = False
            env_action["camera"] = [
                step_data["mouse"]["dy"] * CAMERA_SCALER,
                step_data["mouse"]["dx"] * CAMERA_SCALER,
            ]

            if 0 in step_data["mouse"]["buttons"]:
                env_action["attack"] = 1
                is_null_action = False
            if 1 in step_data["mouse"]["buttons"]:
                env_action["use"] = 1
                is_null_action = False
            if 2 in step_data["mouse"]["buttons"]:
                env_action["pickItem"] = 1
                is_null_action = False

            if step_data["mouse"]["dwheel"] > 0:
                env_action["scrollUp"] = 1
                is_null_action = False
            elif step_data["mouse"]["dwheel"] < 0:
                env_action["scrollDown"] = 1
                is_null_action = False

            n_null_actions = (n_null_actions + 1) if is_null_action else 0
            if (n_null_actions > self.null_action_exclude_threshold) or (
                t < 10 and step_data["serverTick"] < 20
            ):
                self.actions.append(None)
                continue

            if prev_data is not None and prev_data["hotbar"] != step_data["hotbar"]:
                # "selectHotbar.#" used for action tokenizers which don't distinguish
                # between scroll and numkey based hotbar actions, such as the VPT action
                # tokenizer. "selectHotbar.#" differs from "hotbar.#" since the former
                # represents the ground truth of "what hotbar was selected next" while
                # the latter represents "what number keys were pressed", which ignores
                # scrolling and can have more than one value enabled at once due to
                # fatfingering.
                assert prev_action is not None
                prev_action[f"selectHotbar.{step_data['hotbar'] + 1}"] = 1

            if prev_data is not None:
                for k, v in step_data["stats"].items():
                    if "custom" in k:
                        continue
                    event_key = k.split(":")[0][len("minecraft.") :]
                    delta = v - prev_data["stats"].get(k, 0)
                    if delta == 0:
                        continue
                    event_value = k.split(":")[1][len("minecraft.") :]
                    events.append(
                        dict(
                            t=t_filtered,
                            key=event_key,
                            value=event_value,
                        )
                    )

            self.actions.append(env_action)
            prev_action = env_action
            prev_data = step_data
            t_filtered += 1

        with open(self.filepaths["actions"], "w") as f:
            for action in self.actions:
                if action is not None:
                    f.write(json.dumps(action) + "\n")

        with self.filepaths["events"].open("w") as f:
            csvwriter = csv.DictWriter(f, fieldnames=["t", "key", "value"])
            csvwriter.writeheader()
            csvwriter.writerows(events)

        info["length"] = t_filtered
        with open(self.filepaths["info"], "w") as f:
            json.dump(info, f)

    def remove_all(self):
        for filepath in self.filepaths.values():
            if filepath.exists():
                filepath.unlink()

        dirpath_is_empty = not any(self.dirpath.iterdir())
        if not dirpath_is_empty:
            log.warning(f"failed to remove non-empty directory {self.dirpath}")
        else:
            self.dirpath.rmdir()

    def _minerec_height(self):
        if not self.filepaths["options"].exists():
            minerec_height = 720
        else:
            with open(self.filepaths["options"], "r") as f:
                options = json.loads(f.read())

            if "mouseSensitivity" in options and options["mouseSensitivity"] != 0.5:
                log.warning(f"episode at {self.dirpath} has {options['mouseSensitivity']=}")

            # NOTE: I believe this logic for rescaling cursor rendering
            # positions should be more correct than assuming minerec_height = 720, but
            # this logic is not always correct for unknown reasons.
            if "framebufferHeight" not in options:
                log.warning(f"framebufferHeight not found in options for {self.dirpath}")
                minerec_height = 720
            else:
                if "windowHeight" not in options:
                    log.warning(f"windowHeight not found in options for {self.dirpath}")
                    minerec_height = options["framebufferHeight"]
                elif options["framebufferHeight"] != options["windowHeight"]:
                    log.warning(
                        f"{options['framebufferHeight']=} but {options['windowHeight']=} for {self.dirpath}"
                    )
                    minerec_height = options["windowHeight"]
                else:
                    minerec_height = options["framebufferHeight"]

                if minerec_height != 720:
                    log.info(f"episode at {self.dirpath} using {minerec_height=}")
        return minerec_height

    def rewrite_frames(self):
        assert self.metadata is not None and self.actions is not None

        vc = cv2.VideoCapture(self.filepaths["raw_frames"])
        vw = cv2.VideoWriter(
            str(self.dirpath / "frames.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore
            20.0,
            (640, 360),
        )

        try:
            minerec_height = self._minerec_height()
            for step_data, action in zip(self.metadata, self.actions):
                _ = vc.grab()
                if action is None:
                    continue

                _, frame = vc.retrieve()  # frame is in bgr format
                if step_data["isGuiOpen"]:
                    camera_scaling_factor = frame.shape[0] / minerec_height
                    cursor_x = int(step_data["mouse"]["x"] * camera_scaling_factor)
                    cursor_y = int(step_data["mouse"]["y"] * camera_scaling_factor)
                    composite_images_with_alpha(
                        frame, cursor_image, cursor_alpha, cursor_x, cursor_y
                    )
                assert frame.shape == (360, 640, 3)
                vw.write(frame)

        except Exception as e:
            log.warning(f"failed to write frames for {self.dirpath}: {e}")
            log.warning(traceback.format_exc())

        finally:
            vc.release()
            vw.release()

    def cleanup(self):
        if self.filepaths["raw_frames"].exists():
            self.filepaths["raw_frames"].unlink()


class ContractorDownloader:
    def __init__(self, base_path, version: str, null_action_exclude_threshold: int = 0):
        self.base_dirpath = Path(base_path)
        self.version = version
        self.null_action_exclude_threshold = null_action_exclude_threshold

        if version not in index_files:
            raise ValueError(f"unknown version {version!r}; expected one of {sorted(index_files)}")

        # (connect_timeout, read_timeout)
        self.timeout = (5, 60)

        index_response = requests.get(index_files[version], timeout=self.timeout)
        index_response.raise_for_status()
        self.index = index_response.json()
        self.index_base = self.index["basedir"].rstrip("/")

        adapter = HTTPAdapter(
            max_retries=Retry(
                total=3,
                connect=3,
                read=3,
                backoff_factor=1,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=frozenset(["GET"]),
            )
        )
        self.session = requests.Session()
        self.session.mount("https://", adapter)

    def metadata_url(self, idx):
        path = f"{self.index_base}/{self.index['relpaths'][idx]}"
        assert str(path).endswith(".mp4")
        return path.replace(".mp4", ".jsonl")

    def video_url(self, idx):
        path = f"{self.index_base}/{self.index['relpaths'][idx]}"
        assert str(path).endswith(".mp4")
        return path

    def options_url(self, idx):
        path = f"{self.index_base}/{self.index['relpaths'][idx]}"
        assert str(path).endswith(".mp4")
        return path.replace(".mp4", "-options.json")

    def episode(self, idx):
        return EpisodeData(
            self.base_dirpath / f"{self.version}/{idx:>05}",
            self.index["relpaths"][idx],
            self.null_action_exclude_threshold,
        )

    def download(self, idx) -> EpisodeData:
        episode = self.episode(idx)
        episode.dirpath.mkdir(parents=True, exist_ok=True)

        metadata_url = self.metadata_url(idx)
        video_url = self.video_url(idx)
        options_url = self.options_url(idx)

        try:
            log.debug(f"downloading {metadata_url=}")

            metadata_response = self.session.get(metadata_url, timeout=self.timeout)
            metadata_response.raise_for_status()
            metadata = [
                json.loads(line) for line in metadata_response.content.decode().strip().split("\n")
            ]
            episode.metadata = metadata

            log.debug(f"downloading {video_url=}")
            video_response = self.session.get(video_url, timeout=self.timeout)
            video_response.raise_for_status()

            with gzip.open(episode.filepaths["metadata"], "wb") as f:
                f.write(metadata_response.content)

            with episode.filepaths["raw_frames"].open("wb") as f:
                f.write(video_response.content)

            try:
                options_response = self.session.get(options_url, timeout=self.timeout)
                options_response.raise_for_status()
                options = json.loads(options_response.content.decode())
                with open(episode.filepaths["options"], "w") as f:
                    json.dump(options, f)

            except Exception as e:
                log.warning(f"failed options download {self.version} {idx=}: {e}")
                log.warning(traceback.format_exc())

        except Exception as e:
            log.error(f"failed downloading {self.version} {idx=}: {e}")
            log.error(traceback.format_exc())
        return episode

    def __len__(self):
        return len(self.index["relpaths"])


def composite_images_with_alpha(image1, image2, alpha, x, y):
    """Draw image2 over image1 at (x, y) using alpha as the opacity for image2.

    Modifies image1 in-place.
    """
    ch = max(0, min(image1.shape[0] - y, image2.shape[0]))
    cw = max(0, min(image1.shape[1] - x, image2.shape[1]))
    if x < 0 or y < 0 or ch == 0 or cw == 0:
        return
    alpha = alpha[:ch, :cw]
    image1[y : y + ch, x : x + cw, :] = (
        image1[y : y + ch, x : x + cw, :] * (1 - alpha) + image2[:ch, :cw, :] * alpha
    ).astype(np.uint8)
