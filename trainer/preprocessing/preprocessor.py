from moviepy import VideoFileClip
import os

def read_fps(video_base_path:str):

    '''Loads videos from video_base_path, then iterates through them writing name
       and fps in lists, which are then packed into a dictionary. Currently assumes subfolders'''

    list_of_paths = os.listdir(video_base_path)
    vid_names = []
    vid_framerates = []

    for path in list_of_paths:
        for video_name in os.listdir(f"{video_base_path}/{path}"):
            video_path = os.path.join(video_base_path, path, video_name)
            clip = VideoFileClip(video_path)
            vid_names.append(video_name)
            vid_framerates.append(clip.fps)

    # Get frame rate
    fps_dict = {"names": vid_names, "frames": vid_framerates}
    return fps_dict

def set_fps(source_path:str, target_path:str, fps =30):
    '''Reads videos from source path, resamples them and saves them with the same
       folder structure to the target path. Default is 30FPS.This function assumes subfolders.
       Can be made felxible later'''


    list_of_paths = os.listdir(source_path)
    for path in list_of_paths:

        os.mkdir(f"{target_path}/{path}")
        for video_name in os.listdir(f"{source_path}/{path}"):
            video_path = os.path.join(source_path, path, video_name)
            clip = VideoFileClip(video_path)

            write_path = os.path.join(target_path,path, video_name)
            new_clip = clip
            new_clip.write_videofile(write_path, fps=fps, codec="libx264")

    print(f"✅✅✅ Videos resampled to {fps}FPS and saved in {target_path}")
