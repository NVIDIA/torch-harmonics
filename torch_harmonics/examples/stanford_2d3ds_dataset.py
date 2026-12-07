# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2025 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#

import hashlib
import os
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from torch_harmonics.examples.losses import get_quadrature_weights
from torch_harmonics.grid import as_grid

# some specifiers where to find the dataset
DEFAULT_BASE_URL = "https://cvg-data.inf.ethz.ch/2d3ds/no_xyz/"
DEFAULT_TAR_FILE_PAIRS = [
    ("area_1_no_xyz.tar", "area_1"),
    ("area_2_no_xyz.tar", "area_2"),
    ("area_3_no_xyz.tar", "area_3"),
    ("area_4_no_xyz.tar", "area_4"),
    ("area_5a_no_xyz.tar", "area_5a"),
    ("area_5b_no_xyz.tar", "area_5b"),
    ("area_6_no_xyz.tar", "area_6"),
]
DEFAULT_LABELS_URL = "https://raw.githubusercontent.com/alexsax/2D-3D-Semantics/refs/heads/master/assets/semantic_labels.json"

# SHA-256 checksums of the tar files, keyed by filename. Downloads are verified against these
# before extraction, so that a compromised server or an intercepted connection cannot feed us a
# manipulated archive. Files without an entry here are downloaded but not verified, in which case
# a warning is printed. Compute new entries with `sha256sum <tar file>` on a trusted copy.
DEFAULT_TAR_FILE_CHECKSUMS = {
    "area_1_no_xyz.tar": "b02d3b12198a419bfecb0aebb7c0ad13e2f4d017bbc6e93606e9316248a8d374",
    "area_2_no_xyz.tar": "4b23df4e987ffbac7a1e3943bb0cf14ad9e136a5a050c64d7485af01937111f1",
    "area_3_no_xyz.tar": "6ddb3c2742dc870ef361e542d5075c846f9dc464b7b27d01c7aac3eedc32e36c",
    "area_4_no_xyz.tar": "741824ebf7085273410d73e65a3a6e6e293359fb63d1ba5f0ae447be70cd0b58",
    "area_5a_no_xyz.tar": "4541dcff9cc7121c76d72bffff88226361c653d8de43bc1b7815ef3de2fc897e",
    "area_5b_no_xyz.tar": "feec8f709f750ea7a38303b353fdb6cd08f902ec82511b2c17f95d3109204f10",
    "area_6_no_xyz.tar": "ff7dda619a555f0031860ba42c963b3c65487a4db55e90fce4ddd54428e190ed",
}


class _SharedProgress:
    """
    One byte-count progress bar that several download threads feed.

    A bar per thread needs tqdm's ``position``, which redraws rows by moving the cursor --
    something a Jupyter output cell cannot do, so the bars there only appear once flushed.
    A single bar is redrawn in place everywhere. The total is fixed up front: the notebook
    widget bar takes its maximum when it is created and does not follow a growing total.
    """

    def __init__(self, desc, total, initial=0):
        import threading

        from tqdm.auto import tqdm

        self._lock = threading.Lock()
        self._bar = tqdm(desc=desc, total=total, initial=initial, unit="B", unit_scale=True, unit_divisor=1024)

    def update(self, nbytes):
        with self._lock:
            self._bar.update(nbytes)

    def write(self, message):
        # printed above the bar rather than through it
        with self._lock:
            self._bar.write(message)

    def close(self):
        self._bar.close()


class Stanford2D3DSDownloader:
    """
    Convenience class for downloading the 2d3ds dataset :cite:`Armeni2017`.

    Parameters
    ----------
    base_url : str, optional
        Base URL for downloading the dataset, by default DEFAULT_BASE_URL
    local_dir : str, optional
        Local directory to store downloaded files, by default "data"
    checksums : dict of str to str, optional
        Mapping of filename to expected SHA-256 checksum, by default DEFAULT_TAR_FILE_CHECKSUMS.
        Pass a custom mapping when downloading from a mirror, or None to disable verification.
    max_workers : int, optional
        Number of archives downloaded concurrently, by default 4. Each worker downloads,
        verifies and extracts its archive, so extraction overlaps the other downloads. A
        server that limits bandwidth per connection is the usual bottleneck, which is what
        the concurrency works around; set to 1 for strictly sequential downloads.
    chunk_size : int, optional
        Bytes read from the connection per iteration, by default 4 MiB. Small chunks make
        the download CPU-bound in the Python loop on a fast link.

    Notes
    -----
    Archives already present in ``local_dir`` are verified and extracted rather than
    downloaded again, so they can also be fetched by other means first, e.g. with
    ``curl -Z --parallel-max 4 -C - -O -L <base_url>/area_{1,2,3,4,5a,5b,6}_no_xyz.tar``.
    Use :meth:`prepare_dataset` to download and convert in one step.

    References
    ----------
    :cite:`Armeni2017`
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        local_dir: str = "data",
        checksums: Optional[Dict[str, str]] = DEFAULT_TAR_FILE_CHECKSUMS,
        max_workers: int = 4,
        chunk_size: int = 4 * 1024 * 1024,
    ):

        self.base_url = base_url
        self.local_dir = local_dir
        self.max_workers = max(1, int(max_workers))
        self.chunk_size = int(chunk_size)
        self.checksums = checksums if checksums is not None else {}
        self.verify_checksums = checksums is not None
        os.makedirs(self.local_dir, exist_ok=True)

    def _compute_sha256(self, local_path):

        sha256 = hashlib.sha256()
        with open(local_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def _verify_checksum(self, filename, local_path, digest=None, say=print):

        if not self.verify_checksums:
            return

        expected = self.checksums.get(filename)
        if expected is None:
            say(f"Warning: No checksum known for {filename}, skipping integrity check")
            return

        # a download hashes its bytes as they arrive, so only a file found on disk is read again
        if digest is None:
            digest = self._compute_sha256(local_path)
        if digest != expected:
            raise RuntimeError(f"Checksum mismatch for {filename}: expected {expected}, but got {digest}. " f"Remove {local_path} and retry the download.")

    def _download_file(self, filename, progress=None):

        import requests

        url = f"{self.base_url}/{filename}"
        local_path = os.path.join(self.local_dir, filename)
        say = progress.write if progress is not None else print
        if os.path.exists(local_path):
            say(f"Note: Skipping download for {filename}, because it already exists")
            self._verify_checksum(filename, local_path, say=say)
            return local_path

        say(f"Downloading {filename}...")
        temp_path = os.path.splitext(local_path)[0] + ".part"
        part_size = os.stat(temp_path).st_size if os.path.exists(temp_path) else 0

        # Resume logic
        headers = {"Range": f"bytes={part_size}-"} if part_size > 0 else {}

        # a context manager, so the connection is closed however the transfer ends
        with requests.get(url, headers=headers, stream=True, timeout=30) as response:
            # an unsatisfiable range. If the part is exactly as long as the remote file, which
            # the server reports as "bytes */<length>", a previous run wrote the whole archive
            # and stopped before the rename, so it only needs verifying. Anything else is stale
            # or oversized and is fetched again from scratch.
            if part_size > 0 and response.status_code == 416:
                remote_size = response.headers.get("content-range", "").rpartition("/")[2]
                if remote_size.isdigit() and int(remote_size) == part_size:
                    say(f"Note: {filename} was fully downloaded before, finishing it")
                    os.rename(temp_path, local_path)
                    self._verify_checksum(filename, local_path, say=say)
                    return local_path
                say(f"Warning: Partial download of {filename} does not match the remote file, restarting it")
                os.remove(temp_path)
                # the shared bar counted the part as done up front
                if progress is not None:
                    progress.update(-part_size)
                response.close()
                return self._download_file(filename, progress=progress)
            response.raise_for_status()

            # only append if the server honored our range request, otherwise we start from scratch
            resume = part_size > 0 and response.status_code == 206
            offset = part_size if resume else 0
            total_size = int(response.headers.get("content-length", 0)) + offset

            # a shared bar counted the partial file as done up front; if the server ignored
            # the range, those bytes are fetched again, so take them back off
            if progress is not None and part_size > 0 and not resume:
                progress.update(-part_size)

            # hash while writing, so the archive is not read back from disk just to verify it; a
            # resumed download first folds in the part that is already there
            sha256 = hashlib.sha256()
            if resume:
                with open(temp_path, "rb") as f:
                    for chunk in iter(lambda: f.read(self.chunk_size), b""):
                        sha256.update(chunk)

            # a single download reports on a bar of its own; concurrent ones share the caller's,
            # whose total already counts this archive and any part of it already on disk
            own_progress = progress is None
            if own_progress:
                progress = _SharedProgress(filename, total=total_size, initial=offset)
            try:
                with open(temp_path, "ab" if resume else "wb") as f:
                    for chunk in response.iter_content(chunk_size=self.chunk_size):
                        if chunk:
                            f.write(chunk)
                            sha256.update(chunk)
                            progress.update(len(chunk))
            finally:
                if own_progress:
                    progress.close()

        os.rename(temp_path, local_path)
        self._verify_checksum(filename, local_path, digest=sha256.hexdigest(), say=say)

        return local_path

    def _check_tar_members(self, tar):
        # guard against path traversal: reject members which would end up outside local_dir
        base_dir = os.path.abspath(self.local_dir)
        for member in tar.getmembers():
            member_path = os.path.abspath(os.path.join(base_dir, member.name))
            if member_path != base_dir and not member_path.startswith(base_dir + os.sep):
                raise RuntimeError(f"Refusing to extract {member.name}, because it points outside of {self.local_dir}")
            if member.issym() or member.islnk():
                link_path = os.path.abspath(os.path.join(os.path.dirname(member_path), member.linkname))
                if link_path != base_dir and not link_path.startswith(base_dir + os.sep):
                    raise RuntimeError(f"Refusing to extract link {member.name}, because it points outside of {self.local_dir}")

    def _extract_tar(self, tar_path):

        import tarfile

        with tarfile.open(tar_path) as tar:
            # the data filter is available in python 3.12+ and in backports of older versions,
            # otherwise we validate the member paths manually
            if hasattr(tarfile, "data_filter"):
                tar.extractall(path=self.local_dir, filter="data")
            else:
                self._check_tar_members(tar)
                tar.extractall(path=self.local_dir)
            tar_filenames = tar.getnames()
            extracted_dir = tar_filenames[0]
            os.remove(tar_path)
            return extracted_dir

    def download_dataset(self, file_extracted_directory_pairs=DEFAULT_TAR_FILE_PAIRS):
        """
        Download, verify and extract the dataset archives, and fetch the semantic label list.

        Archives whose extracted folder already exists in ``local_dir`` are skipped. Each archive is deleted after extraction.

        Parameters
        ----------
        file_extracted_directory_pairs : list of tuple of str, optional
            List of ``(tar_filename, extracted_folder_name)`` pairs, by default DEFAULT_TAR_FILE_PAIRS

        Returns
        -------
        data_folders : list of str
            Names of the extracted directories, relative to ``local_dir``, in the order of ``file_extracted_directory_pairs``
        class_labels : list of str
            Semantic labels from the dataset's ``semantic_labels.json``, indexed by the RGB-encoded label id
        """
        from concurrent.futures import ThreadPoolExecutor

        import requests

        pairs = list(file_extracted_directory_pairs)

        # one bar for all archives, fed by every worker; see _SharedProgress. Its total is
        # the size of every archive still to fetch, asked for up front with a HEAD request,
        # and whatever part of one a previous run left behind counts as already done.
        total, done = 0, 0
        for file, extracted_folder_name in pairs:
            local_path = os.path.join(self.local_dir, file)
            if os.path.exists(os.path.join(self.local_dir, extracted_folder_name)) or os.path.exists(local_path):
                continue
            # the size only feeds the bar, so a mirror that refuses HEAD but serves GET must
            # not stop the download; the bar's total is then just short by this archive
            try:
                head = requests.head(f"{self.base_url}/{file}", allow_redirects=True, timeout=30)
                head.raise_for_status()
                total += int(head.headers.get("content-length", 0))
            except requests.RequestException:
                pass
            temp_path = os.path.splitext(local_path)[0] + ".part"
            if os.path.exists(temp_path):
                done += os.stat(temp_path).st_size
        progress = _SharedProgress("Stanford 2D-3D-S", total=total, initial=done)

        def fetch(file, extracted_folder_name):
            if os.path.exists(os.path.join(self.local_dir, extracted_folder_name)):
                progress.write(f"Warning: Skipping D/L for '{file}' because folder '{extracted_folder_name}' already exists")
                return extracted_folder_name
            # download, verify and extract in the same worker, so one archive is extracted
            # while the others are still downloading
            return self._extract_tar(self._download_file(file, progress=progress))

        # the archives are independent and each extracts into its own folder, so they can be
        # fetched concurrently; map returns the folders in the order they were listed
        try:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(pairs)))) as pool:
                data_folders = list(pool.map(fetch, *zip(*pairs))) if pairs else []
        finally:
            progress.close()

        labels_json_url = DEFAULT_LABELS_URL
        class_labels = requests.get(labels_json_url).json()
        return data_folders, class_labels

    def _rgb_to_id(self, img, class_labels_map, class_labels_indices):

        # Convert to int32 first to avoid overflow
        r = img[..., 0].astype(np.int32)
        g = img[..., 1].astype(np.int32)
        b = img[..., 2].astype(np.int32)
        lookup_indices = r * 256 * 256 + g * 256 + b

        def _convert(lookup: int) -> int:
            # the dataset has a bad label for clutter, so we need to fix it
            # clutter is 855309, but the labels file has it as 3341
            # The original conversion used uint8, which overflowed the clutter label to 3341
            # this is a fix to handle that accidental usage of undefined overflow behavior
            if lookup == 855309:
                label = class_labels_map[3341]  # clutter
            else:
                label = class_labels_map[lookup]
            class_index = class_labels_indices.index(label)
            return class_index

        lookup_fn = np.vectorize(_convert)

        return lookup_fn(lookup_indices)

    def convert_dataset(
        self,
        data_folders,
        class_labels,
        rgb_path: str = "pano/rgb",
        semantic_path: str = "pano/semantic",
        depth_path: str = "pano/depth",
        output_filename="semantic",
        dataset_file: str = "stanford_2d3ds_dataset.h5",
        downsampling_factor: int = 16,
        remove_alpha_channel: bool = True,
    ):
        """
        Convert the downloaded dataset to HDF5 format for efficient loading.

        The file holds the RGB panoramas ``rgb`` (float32, ``(N, C, H, W)`` with values in ``[0, 1]``, ``C = 3`` if the alpha channel is removed), the class indices ``semantic``
        (int64, ``(N, H, W)``), the depth ``depth`` (float32, ``(N, H, W)``, raw 16-bit values divided by 65536), the sorted class names ``class_labels``, the source
        file paths, quadrature-weighted statistics of RGB and depth, and the area-weighted class histogram averaged over samples.

        Parameters
        ----------
        data_folders : list of str
            Extracted data folder names, relative to ``local_dir``
        class_labels : list of str
            Semantic labels as returned by :meth:`download_dataset`. Labels are reduced to their class name (the part before the first ``"_"``).
        rgb_path : str, optional
            Relative path to RGB images within each data folder, by default "pano/rgb"
        semantic_path : str, optional
            Relative path to semantic labels within each data folder, by default "pano/semantic"
        depth_path : str, optional
            Relative path to depth images within each data folder, by default "pano/depth"
        output_filename : str, optional
            Suffix of the semantic label files, which are named ``<prefix>_<output_filename>.png``, by default "semantic"
        dataset_file : str, optional
            Output HDF5 filename, created in ``local_dir``, by default "stanford_2d3ds_dataset.h5"
        downsampling_factor : int, optional
            Factor by which height and width are divided (integer division), by default 16
        remove_alpha_channel : bool, optional
            Whether to composite the RGB images onto a white background and drop the alpha channel, by default True

        Returns
        -------
        str
            Path to the created HDF5 dataset file

        Raises
        ------
        ValueError
            If no complete (rgb, semantic, depth) sample is found.
        """
        converted_dataset_path = os.path.join(self.local_dir, dataset_file)

        import h5py as h5
        from PIL import Image
        from tqdm import tqdm

        file_paths = []

        min_vals = None
        max_vals = None

        # condition class labels first:
        class_labels_map = [label.split("_")[0] for label in class_labels]
        class_labels_indices = sorted(list(set(class_labels_map)))

        # get all the file path input, output pairs
        for base_path in data_folders:

            rgb_dir = os.path.join(self.local_dir, base_path, rgb_path)
            semantic_dir = os.path.join(self.local_dir, base_path, semantic_path)
            depth_dir = os.path.join(self.local_dir, base_path, depth_path)

            if os.path.exists(rgb_dir) and os.path.exists(semantic_dir) and os.path.exists(depth_dir):
                for file_input in os.listdir(rgb_dir):
                    if not file_input.endswith(".png"):
                        continue
                    rgb_filepath = os.path.join(rgb_dir, file_input)
                    semantic_filepath = "_".join(os.path.splitext(os.path.basename(rgb_filepath))[0].split("_")[:-1]) + f"_{output_filename}.png"
                    semantic_filepath = os.path.join(semantic_dir, semantic_filepath)
                    depth_filepath = "_".join(os.path.splitext(os.path.basename(rgb_filepath))[0].split("_")[:-1]) + "_depth.png"
                    depth_filepath = os.path.join(depth_dir, depth_filepath)
                    if not os.path.exists(semantic_filepath):
                        print(f"Warning: Couldn't find output file in pair: ({rgb_filepath},{semantic_filepath})")
                        continue

                    if not os.path.exists(depth_filepath):
                        print(f"Warning: Couldn't find depth file in pair: ({rgb_filepath},{depth_filepath})")
                        continue

                    file_paths.append((rgb_filepath, semantic_filepath, depth_filepath))
            elif not os.path.exists(rgb_dir):
                print("Warning: RGB dir doesn't exist: ", rgb_dir)
                continue
            elif not os.path.exists(semantic_dir):
                print("Warning: Semantic dir doesn't exist: ", semantic_dir)
                continue
            elif not os.path.exists(depth_dir):
                print("Warning: Depth dir doesn't exist: ", depth_dir)
                continue

        num_samples = len(file_paths)

        if num_samples > 0:
            first_rgb, first_semantic, first_depth = file_paths[0]
            first_rgb = np.array(Image.open(first_rgb))
            # first_semantic = np.array(Image.open(first_semantic))
            # first_depth = np.array(Image.open(first_depth))

            rgb_shape = first_rgb.shape
            img_shape = (rgb_shape[0] // downsampling_factor, rgb_shape[1] // downsampling_factor)
            rgb_channels = rgb_shape[2]

            if remove_alpha_channel:
                rgb_channels = 3
        else:
            raise ValueError("No samples found")

        # create the dataset file
        with h5.File(converted_dataset_path, "w") as h5file:
            rgb_data = h5file.create_dataset("rgb", (num_samples, rgb_channels, *img_shape), "f4")
            semantic_data = h5file.create_dataset("semantic", (num_samples, *img_shape), "i8")
            depth_data = h5file.create_dataset("depth", (num_samples, *img_shape), "f4")
            h5file.create_dataset("class_labels", data=class_labels_indices)
            num_classes = len(set(class_labels_indices))
            data_source_path = h5file.create_dataset("data_source_path", (num_samples,), dtype=h5.string_dtype(encoding="utf-8"))
            data_target_path = h5file.create_dataset("data_target_path", (num_samples,), dtype=h5.string_dtype(encoding="utf-8"))

            # prepare computation of the class histogram
            class_histogram = np.zeros(num_classes)
            # per-point solid-angle weights straight from the descriptor, normalized to
            # sum to 1 over the sphere
            quad_weights = as_grid("equiangular", nlat=tuple(img_shape)[0], nlon=tuple(img_shape)[1]).quad_weights
            quad_weights = quad_weights.reshape(*img_shape) / (4.0 * torch.pi)
            quad_weights = quad_weights.numpy()

            for count in tqdm(range(num_samples), desc="preparing dataset"):
                # open image
                img = Image.open(file_paths[count][0])

                # downsampling
                if downsampling_factor != 1:
                    # first width, then weight, weird
                    img = img.resize(size=(img_shape[1], img_shape[0]), resample=Image.BILINEAR)

                # remove alpha channel if requested
                if remove_alpha_channel:
                    img = img.convert("RGBA")
                    background = Image.new("RGBA", img.size, (255, 255, 255))
                    # compoe foreground and background and remove alpha channel
                    img = np.array(Image.alpha_composite(background, img))
                    r_data = img[:, :, :3]
                else:
                    r_data = np.array(img)

                # transpose to channels first
                r_data = np.transpose(r_data / 255.0, axes=(2, 0, 1))

                # write to disk
                rgb_data[count, ...] = r_data[...]
                data_source_path[count] = file_paths[count][0]

                # compute stats -> segmentation
                # min/max
                tmp_min = np.min(r_data, axis=(1, 2))
                tmp_max = np.max(r_data, axis=(1, 2))
                # mean/var
                tmp_mean = np.sum(r_data * quad_weights[np.newaxis, :, :], axis=(1, 2))
                tmp_m2 = np.sum(np.square(r_data - tmp_mean[:, np.newaxis, np.newaxis]) * quad_weights[np.newaxis, :, :])
                if count == 0:
                    # min/max
                    min_vals = tmp_min
                    max_vals = tmp_max
                    # mean/var
                    mean_vals = tmp_mean
                    m2_vals = tmp_m2
                else:
                    # min/max
                    min_vals = np.minimum(min_vals, tmp_min)
                    max_vals = np.minimum(max_vals, tmp_max)
                    # mean/var
                    delta = tmp_mean - mean_vals
                    mean_vals += delta / float(count + 1)
                    m2_vals += tmp_m2 + delta * delta * float(count / (count + 1))

                # get the target
                sem = Image.open(file_paths[count][1])

                # downsampling
                if downsampling_factor != 1:
                    sem = sem.resize(size=(img_shape[1], img_shape[0]), resample=Image.NEAREST)

                sem_data = np.array(sem, dtype=np.uint32)

                # map to classes
                sem_data = self._rgb_to_id(sem_data, class_labels_map, class_labels_indices)

                # write to file
                semantic_data[count, ...] = sem_data[...]
                data_target_path[count] = file_paths[count][1]

                # Here we want depth
                dep = Image.open(file_paths[count][2])

                if downsampling_factor != 1:
                    dep = dep.resize(size=(img_shape[1], img_shape[0]), resample=Image.NEAREST)
                dep_data = np.array(dep)

                depth_data[count, ...] = dep_data[...] / 65536.0

                # compute stats -> depth
                # min/max
                tmp_min_depth = np.min(dep_data, axis=(0, 1))
                tmp_max_depth = np.max(dep_data, axis=(0, 1))
                # mean/var
                tmp_mean_depth = np.sum(dep_data * quad_weights[:, :])
                tmp_m2_depth = np.sum(np.square(dep_data - tmp_mean_depth) * quad_weights[:, :])
                if count == 0:
                    min_vals_depth = tmp_min_depth
                    max_vals_depth = tmp_max_depth
                    mean_vals_depth = tmp_mean_depth
                    m2_vals_depth = tmp_m2_depth
                else:
                    min_vals_depth = np.minimum(min_vals_depth, tmp_min_depth)
                    max_vals_depth = np.minimum(max_vals_depth, tmp_max_depth)
                    delta = tmp_mean_depth - mean_vals_depth
                    mean_vals_depth += delta / float(count + 1)
                    m2_vals_depth += tmp_m2_depth + delta * delta * float(count / (count + 1))

                # update the class histogram
                for c in range(num_classes):
                    class_histogram[c] += quad_weights[sem_data == c].sum()

            # record min/max
            h5file.create_dataset("min_rgb", data=min_vals.astype(np.float32))
            h5file.create_dataset("max_rgb", data=max_vals.astype(np.float32))
            h5file.create_dataset("mean_rgb", data=mean_vals.astype(np.float32))
            std_vals = np.sqrt(m2_vals / float(num_samples - 1))
            h5file.create_dataset("std_rgb", data=std_vals.astype(np.float32))

            # record min/max
            h5file.create_dataset("min_depth", data=min_vals_depth.astype(np.float32))
            h5file.create_dataset("max_depth", data=max_vals_depth.astype(np.float32))
            h5file.create_dataset("mean_depth", data=mean_vals_depth.astype(np.float32))
            std_vals_depth = np.sqrt(m2_vals_depth / float(num_samples - 1))
            h5file.create_dataset("std_depth", data=std_vals_depth.astype(np.float32))

            # record class histogram
            class_histogram = class_histogram / num_samples
            h5file.create_dataset("class_histogram", data=class_histogram.astype(np.float32))

        return converted_dataset_path

    def prepare_dataset(self, file_extracted_directory_pairs=DEFAULT_TAR_FILE_PAIRS, dataset_file: str = "stanford_2d3ds_dataset.h5", downsampling_factor: int = 16):
        """
        Download and convert the dataset, unless the HDF5 file already exists.

        Runs :meth:`download_dataset` followed by :meth:`convert_dataset`. If ``local_dir/dataset_file`` exists, nothing is downloaded or converted.

        Parameters
        ----------
        file_extracted_directory_pairs : list of tuple of str, optional
            List of ``(tar_filename, extracted_folder_name)`` pairs, by default DEFAULT_TAR_FILE_PAIRS
        dataset_file : str, optional
            HDF5 filename in ``local_dir``, by default "stanford_2d3ds_dataset.h5"
        downsampling_factor : int, optional
            Factor by which height and width are divided, by default 16

        Returns
        -------
        str
            Path to the HDF5 dataset file

        Raises
        ------
        ImportError
            If the download is needed and ``requests`` (part of the ``2d3ds`` extras) is not installed.
        """

        converted_dataset_path = os.path.join(self.local_dir, dataset_file)
        if os.path.exists(converted_dataset_path):
            print(
                f"Dataset file at {converted_dataset_path} already exists. Skipping download and conversion. If you want to create a new dataset file, delete or rename the existing file."
            )
            return converted_dataset_path

        try:
            import requests  # noqa: F401
        except ImportError:
            raise ImportError("Downloading the Stanford 2D-3D-S dataset requires the '2d3ds' extras. " "Install them with: pip install torch-harmonics[2d3ds]")

        data_folders, class_labels = self.download_dataset(file_extracted_directory_pairs=file_extracted_directory_pairs)
        converted_dataset_path = self.convert_dataset(data_folders=data_folders, class_labels=class_labels, dataset_file=dataset_file, downsampling_factor=downsampling_factor)

        self.converted_dataset_path = converted_dataset_path

        return self.converted_dataset_path


class StanfordSegmentationDataset(Dataset):
    """
    Spherical segmentation dataset from :cite:`Armeni2017`.

    Reads the HDF5 file written by :meth:`Stanford2D3DSDownloader.convert_dataset`. Each item is a pair ``(rgb, semantic)`` of numpy arrays: the RGB input of shape
    ``input_shape`` and the integer class indices of shape ``target_shape``. Class indices outside ``[0, num_classes)`` are set to -100.

    Parameters
    ----------
    dataset_file : str
        Path to the HDF5 dataset file
    ignore_alpha_channel : bool, optional
        Whether to return only the first three (RGB) input channels, by default True
    exclude_polar_fraction : float, optional
        Fraction of latitude rows at each pole whose targets are set to -100 (ignored), by default 0

    References
    ----------
    :cite:`Armeni2017`
    """

    def __init__(
        self,
        dataset_file,
        ignore_alpha_channel=True,
        exclude_polar_fraction=0,
    ):

        import h5py as h5

        self.dataset_file = dataset_file
        self.exclude_polar_fraction = exclude_polar_fraction

        with h5.File(self.dataset_file, "r") as h5file:
            self.img_rgb = h5file["rgb"][0].shape
            self.img_seg = h5file["semantic"][0].shape
            self.num_samples = h5file["rgb"].shape[0]
            self.num_classes = h5file["class_labels"].shape[0]

            self.class_labels = [class_name.decode("utf-8") for class_name in h5file["class_labels"][...].tolist()]
            self.class_histogram = np.array(h5file["class_histogram"][...])
            self.class_histogram = self.class_histogram / self.class_histogram.sum()

            self.mean = h5file["mean_rgb"][...]
            self.std = h5file["std_rgb"][...]
            self.min = h5file["min_rgb"][...]
            self.max = h5file["max_rgb"][...]

            self.img_filepath = h5file["data_source_path"][...]
            self.tar_filepath = h5file["data_target_path"][...]

        if ignore_alpha_channel:
            self.img_rgb = (3, self.img_rgb[1], self.img_rgb[2])

        # open file and check for
        self.h5file = None
        self.rgb = None
        self.semantic = None

        # return index set to false by default
        # when true, the __getitem__ method will return the index of the input,target pair
        self.return_index = False

    @property
    def target_shape(self):
        """tuple of int: Shape ``(nlat, nlon)`` of a target."""
        return self.img_seg

    @property
    def input_shape(self):
        """tuple of int: Shape ``(channels, nlat, nlon)`` of an input."""
        return self.img_rgb

    def set_return_index(self, return_index: bool):
        """
        Set the ``return_index`` attribute.

        ``__getitem__`` of this class does not read it and always returns ``(rgb, semantic)``; wrap the dataset in :class:`StanfordDatasetSubset` to get the
        sample index returned.

        Parameters
        ----------
        return_index : bool
            New value of the attribute
        """
        self.return_index = return_index

    def get_img_filepath(self, idx: int):
        """
        Return the source path of the RGB image of a sample.

        Parameters
        ----------
        idx : int
            Sample index

        Returns
        -------
        bytes or str
            Path as recorded in the HDF5 file at conversion time
        """
        return self.img_filepath[idx]

    def get_tar_filepath(self, idx: int):
        """
        Return the source path of the semantic label image of a sample.

        Parameters
        ----------
        idx : int
            Sample index

        Returns
        -------
        bytes or str
            Path as recorded in the HDF5 file at conversion time
        """
        return self.tar_filepath[idx]

    def _id_to_class(self, class_id):
        if class_id > self.num_classes:
            print("WARNING: ID > number of classes!")
            return None
        return self.segmentation_classes[class_id]

    def _mask_invalid(self, tar):
        return np.where(tar >= self.num_classes, -100, tar)

    def __len__(self):
        return self.num_samples

    def _init_files(self):
        import h5py as h5

        self.h5file = h5.File(self.dataset_file, "r")
        self.rgb = self.h5file["rgb"]
        self.semantic = self.h5file["semantic"]

    def reset(self):
        """Close the HDF5 file, if open. It is reopened on the next item access, e.g. in a new worker process."""
        self.rgb = None
        self.semantic = None
        if self.h5file is not None:
            self.h5file.close()
            del self.h5file
        self.h5file = None

    def __getitem__(self, idx, mask_invalid=True):

        if self.h5file is None:
            # init files
            self._init_files()

        rgb = self.rgb[idx, 0 : self.img_rgb[0], 0 : self.img_rgb[1], 0 : self.img_rgb[2]]
        sem = self.semantic[idx, 0 : self.img_seg[0], 0 : self.img_seg[1]]
        if mask_invalid:
            sem = self._mask_invalid(sem)

        if self.exclude_polar_fraction > 0:
            hcut = int(self.exclude_polar_fraction * sem.shape[0])
            if hcut > 0:
                sem[0:hcut, :] = -100
                sem[-hcut:, :] = -100

        return rgb, sem


class StanfordDatasetSubset(Subset):
    """
    Subset of a Stanford 2D-3D-S dataset that can also return the sample index.

    Items are ``(input, target)``, or ``(input, target, index)`` if ``return_index`` is set, where ``index`` is the index into the underlying dataset.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Underlying dataset, e.g. :class:`StanfordSegmentationDataset` or :class:`StanfordDepthDataset`
    indices : sequence of int
        Indices of the underlying dataset that make up the subset
    return_index : bool, optional
        Whether items include the index into the underlying dataset, by default False
    """

    def __init__(self, dataset, indices, return_index=False):
        super().__init__(dataset, indices)
        self.return_index = return_index
        self.dataset = dataset

    def set_return_index(self, value):
        """
        Set whether items include the index into the underlying dataset.

        Parameters
        ----------
        value : bool
            New value of ``return_index``
        """
        self.return_index = value

    def __getitem__(self, index):
        real_index = self.indices[index]
        data = self.dataset[real_index]

        if self.return_index:
            return data[0], data[1], real_index
        else:
            # Otherwise, return only (data, target)
            return data[0], data[1]


class StanfordDepthDataset(Dataset):
    """
    Spherical depth estimation dataset from :cite:`Armeni2017`.

    Reads the HDF5 file written by :meth:`Stanford2D3DSDownloader.convert_dataset`. Each item is a pair ``(rgb, depth)`` of numpy arrays: the RGB input of shape
    ``input_shape`` and the depth of shape ``target_shape``. Invalid depth, i.e. points at the maximum depth value of the sample, is set to 0.

    Parameters
    ----------
    dataset_file : str
        Path to the HDF5 dataset file
    ignore_alpha_channel : bool, optional
        Whether to return only the first three (RGB) input channels, by default True
    log_depth : bool, optional
        Whether to return ``log(1 + depth)`` instead of the depth, by default False
    exclude_polar_fraction : float, optional
        Fraction of latitude rows at each pole whose depth is set to 0 (invalid), by default 0.0

    References
    ----------
    :cite:`Armeni2017`
    """

    def __init__(self, dataset_file, ignore_alpha_channel=True, log_depth=False, exclude_polar_fraction=0.0):

        import h5py as h5

        self.dataset_file = dataset_file
        self.log_depth = log_depth
        self.exclude_polar_fraction = exclude_polar_fraction
        with h5.File(self.dataset_file, "r") as h5file:
            self.img_rgb = h5file["rgb"][0].shape
            self.img_depth = h5file["depth"][0].shape
            self.num_samples = h5file["rgb"].shape[0]

            self.mean_in = h5file["mean_rgb"][...]
            self.std_in = h5file["std_rgb"][...]
            self.min_in = h5file["min_rgb"][...]
            self.max_in = h5file["max_rgb"][...]

            self.mean_out = h5file["mean_depth"][...]
            self.std_out = h5file["std_depth"][...]
            self.min_out = h5file["min_depth"][...]
            self.max_out = h5file["max_depth"][...]

        if ignore_alpha_channel:
            self.img_rgb = (3, self.img_rgb[1], self.img_rgb[2])

        # open file and check for
        self.h5file = None
        self.rgb = None
        self.depth = None

    @property
    def target_shape(self):
        """tuple of int: Shape ``(nlat, nlon)`` of a target."""
        return self.img_depth

    @property
    def input_shape(self):
        """tuple of int: Shape ``(channels, nlat, nlon)`` of an input."""
        return self.img_rgb

    def __len__(self):
        return self.num_samples

    def _init_files(self):
        import h5py as h5

        self.h5file = h5.File(self.dataset_file, "r")
        self.rgb = self.h5file["rgb"]
        self.depth = self.h5file["depth"]

    def reset(self):
        """Close the HDF5 file, if open. It is reopened on the next item access, e.g. in a new worker process."""
        self.rgb = None
        self.depth = None
        if self.h5file is not None:
            self.h5file.close()
            del self.h5file
        self.h5file = None

    def _mask_invalid(self, tar):
        return tar * np.where(tar == tar.max(), 0, 1)

    def __getitem__(self, idx, mask_invalid=True):

        if self.h5file is None:
            # init files
            self._init_files()

        rgb = self.rgb[idx, 0 : self.img_rgb[0], 0 : self.img_rgb[1], 0 : self.img_rgb[2]]

        depth = self.depth[idx, 0 : self.img_depth[0], 0 : self.img_depth[1]]
        if mask_invalid:
            depth = self._mask_invalid(depth)

        if self.exclude_polar_fraction > 0:
            hcut = int(self.exclude_polar_fraction * depth.shape[0])
            if hcut > 0:
                depth[0:hcut, :] = 0
                depth[-hcut:, :] = 0

        if self.log_depth:
            depth = np.log(1 + depth)

        return rgb, depth


def compute_stats_s2(dataset: Dataset, normalize_target: bool = False):
    """
    Compute per-channel means and standard deviations of a dataset on the sphere.

    Per-sample means and variances are integrated with the normalized quadrature weights of an equiangular grid matching the input resolution and combined
    across samples with the parallel Welford algorithm (https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance).

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Dataset whose items are ``(inp, tar)`` with ``inp`` of shape ``(channels, nlat, nlon)``, e.g. :class:`StanfordSegmentationDataset`.
    normalize_target : bool, optional
        Whether to compute statistics of the target as well, by default False. Target points equal to 0 are treated as invalid and excluded, as in
        :class:`StanfordDepthDataset`.

    Returns
    -------
    tuple of numpy.ndarray
        ``(inp_means, inp_stds)`` of shape ``(channels,)``, float32. With ``normalize_target``, followed by ``(tar_means, tar_stds)``, of shape ``(1,)`` for a
        target of shape ``(nlat, nlon)``.
    """

    nexamples = len(dataset)
    count = 0
    for isample in range(nexamples):
        token = dataset[isample]

        # dimension of inp and tar are (3, nlat, nlon)
        inp, tar = token

        # pre-compute quadrature weights
        if isample == 0:
            quad_weights = get_quadrature_weights(as_grid("equiangular", nlat=inp.shape[1], nlon=inp.shape[2]), tile=True).numpy().astype(np.float64)

        # this is a special case for the depth dataset
        # TODO: maybe make this an argument
        if normalize_target:
            mask = np.where(tar == 0, 0, 1)
            masked_area = np.sum(mask * quad_weights[np.newaxis, :, :], axis=(-2, -1))

        # get initial welford values
        if isample == 0:
            # input
            inp_means = np.sum(inp * quad_weights[np.newaxis, :, :], axis=(-2, -1))
            inp_m2s = np.sum(np.square(inp - inp_means[:, np.newaxis, np.newaxis]) * quad_weights[np.newaxis, :, :], axis=(-2, -1))

            # target
            if normalize_target:
                tar_means = np.sum(mask * tar * quad_weights[np.newaxis, :, :], axis=(-2, -1)) / masked_area
                tar_m2s = np.sum(mask * np.square(tar - tar_means[:, np.newaxis, np.newaxis]) * quad_weights[np.newaxis, :, :], axis=(-2, -1)) / masked_area

            # update count
            count = 1

        # do welford update
        else:
            # input
            # get new mean and m2
            inp_mean = np.sum(inp * quad_weights[np.newaxis, :, :], axis=(-2, -1))
            inp_m2 = np.sum(np.square(inp - inp_mean[:, np.newaxis, np.newaxis]) * quad_weights[np.newaxis, :, :], axis=(-2, -1))
            # update welford values
            inp_delta = inp_mean - inp_means
            inp_m2s = inp_m2s + inp_m2 + inp_delta**2 * count / float(count + 1)
            inp_means = inp_means + inp_delta / float(count + 1)

            # target
            if normalize_target:
                # get new mean and m2
                tar_mean = np.sum(mask * tar * quad_weights[np.newaxis, :, :], axis=(-2, -1)) / masked_area
                tar_m2 = np.sum(mask * np.square(tar - tar_mean[:, np.newaxis, np.newaxis]) * quad_weights[np.newaxis, :, :], axis=(-2, -1)) / masked_area
                # update welford values
                tar_delta = tar_mean - tar_means
                tar_m2s = tar_m2s + tar_m2 + tar_delta**2 * count / float(count + 1)
                tar_means = tar_means + tar_delta / float(count + 1)

            # update count
            count += 1

    # finalize
    inp_stds = np.sqrt(inp_m2s / float(count))
    result = (inp_means.astype(np.float32), inp_stds.astype(np.float32))

    if normalize_target:
        tar_stds = np.sqrt(tar_m2s / float(count))
        result += (tar_means.astype(np.float32), tar_stds.astype(np.float32))

    return result
