import os
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

def ffmpeg_executable():
    installed = shutil.which('ffmpeg')
    if installed:
        return installed
    import imageio_ffmpeg
    bundled = imageio_ffmpeg.get_ffmpeg_exe()
    if not Path(bundled).is_file() or not os.access(bundled, os.X_OK):
        raise RuntimeError('no existing local ffmpeg binary is available')
    return bundled


def verify_video(path, *, width, height, fps, frames):
    probe_executable = shutil.which('ffprobe')
    if probe_executable:
        probe = subprocess.run([
            probe_executable, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration',
            '-show_entries', 'format=duration', '-of', 'json', str(path)],
            check=True, capture_output=True, text=True, timeout=60)
        data = dict(json.loads(probe.stdout), backend='ffprobe')
    else:
        import imageio_ffmpeg
        reader = imageio_ffmpeg.read_frames(str(path), pix_fmt='rgb24')
        try:
            metadata = next(reader)
            decoded = 0
            for frame in reader:
                if len(frame) != width * height * 3:
                    raise RuntimeError('decoded video frame dimensions mismatch')
                decoded += 1
        finally:
            reader.close()
        actual_width, actual_height = metadata['size']
        rate = str(Fraction(float(metadata['fps'])).limit_denominator(100000))
        if '/' not in rate:
            rate += '/1'
        data = dict(backend='bundled_ffmpeg_decode', decoder_binary=ffmpeg_executable(),
                    decoder_metadata=metadata, streams=[dict(width=actual_width, height=actual_height,
                        r_frame_rate=rate, nb_read_frames=str(decoded))])
    streams = data.get('streams', [])
    if len(streams) != 1:
        raise RuntimeError('video verification did not find one stream')
    stream = streams[0]
    if (stream.get('width') != width or stream.get('height') != height
            or stream.get('r_frame_rate') != f'{fps}/1'
            or int(stream.get('nb_read_frames', -1)) != frames):
        raise RuntimeError('video verification dimensions/fps/frame count mismatch')
    return data


class FFmpegWriter:
    def __init__(self, path, *, width=640, height=480, fps=25):
        self.path, self.width, self.height, self.fps = Path(path), width, height, fps
        self.frames = 0
        self.stderr = self.path.with_suffix('.ffmpeg.log').open('xb')
        self.process = subprocess.Popen([
            ffmpeg_executable(), '-n', '-loglevel', 'error', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s:v', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
            '-r', str(fps), '-movflags', '+faststart', str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.stderr)
        self.finished = False

    def write(self, frame):
        if frame.shape != (self.height, self.width, 3) or str(frame.dtype) != 'uint8':
            raise ValueError('renderer must produce exact uint8 RGB frame dimensions')
        self.process.stdin.write(frame.tobytes())
        self.frames += 1

    def finish(self):
        if not self.finished:
            self.process.stdin.close()
            code = self.process.wait(timeout=60)
            self.stderr.close()
            self.finished = True
            if code:
                raise RuntimeError(f'ffmpeg failed with status{code}')
        return verify_video(self.path, width=self.width, height=self.height, fps=self.fps, frames=self.frames)

    def abort(self):
        if not self.finished:
            try:
                self.process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            self.stderr.close()
            self.finished = True
