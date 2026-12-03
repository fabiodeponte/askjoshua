---
name: youtube-download
description: When the user wants to download a video or its audio from YouTube (or another video site) to this computer.
---

1. If the yt-dlp package is missing, install it with install_package("yt-dlp").
2. Download with run_python. The file goes in the workspace:

```python
import yt_dlp
url = "THE ADDRESS"
with yt_dlp.YoutubeDL({"outtmpl": "%(title)s.%(ext)s", "format": "mp4/best"}) as y:
    info = y.extract_info(url)
    print(y.prepare_filename(info))
```

For the audio only, use {"format": "bestaudio", "outtmpl": "%(title)s.%(ext)s"} instead.
3. Tell the user the file's name. If they want a transcript, use the transcribe tool on the downloaded file.
4. If the download fails because there is no internet in this chat, say so instead of retrying.
