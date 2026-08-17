# Flux Virtual Try-On Application

## How to run

```bash
# 1. Create and activate a virtual environment (first time only)
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
python app.py
```

Once running, open the app in your browser at: **http://127.0.0.1:5000**

## What this project does
This is a web application that lets users see how clothing looks on a person without physically trying it on. A user uploads a photo of a person and a photo of a garment, and the system uses an AI model to generate a new picture showing the person wearing that item.

## Project structure
```text
flux app/
├── app.py               # The main web server that hosts the UI and handles requests.
├── flux_client.py       # The code that talks to the remote AI model on Google Cloud.
├── prompts.py           # Helper code to load text prompts from the folder below.
├── prompts/             # Folders of text files containing instructions for the AI model.
├── static/              # Contains the frontend logic (app.js) and styles (style.css).
├── templates/           # Contains the HTML layouts for the website.
└── requirements.txt     # A list of Python packages needed to run the server.
```

## Request lifecycle

Here is what happens when a user clicks "Generate" on the website:

1. **Client Submission:** The frontend code (`static/app.js`) gathers the selected category, prompt, and the two uploaded images, then sends them to the `/api/generate` route on the backend.
2. **Preprocessing:** In `app.py`, the `_collect_two_images` function reads the uploaded images or downloads them from provided URLs. It then converts the images into text (base64 encoding) because the AI model requires the images to be sent in a text-based format over the internet.
3. **Prompt Loading:** The server looks up the exact instructions (prompt text) for the AI model by calling `prompts.py`, using the category and prompt label the user picked.
4. **Submitting the Job:** The `app.py` server hands the prompt and images off to `flux_client.py`. This client sends the request over the internet to a powerful computer on Google Cloud where the AI model actually lives. This happens because the model is too large to run on a normal server.
5. **Waiting (Polling):** Image generation takes a long time. Instead of waiting on a single connection that might time out, `flux_client.py` uses a polling system. It repeatedly asks the Google Cloud server "Are you done yet?" every few seconds.
6. **Downloading Results:** Once the model finishes, `flux_client.py` gets a download link. It downloads the generated images, turns them back into base64 text, and returns them to `app.py`.
7. **Returning to User:** `app.py` sends these images back to the user's browser, and the frontend (`app.js`) displays them on the screen.

## Key files and functions

| File | Function | What it does | Why it's needed |
|------|----------|--------------|-----------------|
| `app.py` | `api_generate` | Receives the user's request, gets the prompt, and asks the AI to make the image. | Acts as the traffic controller, connecting the website to the heavy lifting of the AI model. |
| `app.py` | `_collect_two_images` | Grabs the user's two images and turns them into base64 text. | Ensures the data is in the exact format the Flux client expects before we try to send it over the network. |
| `flux_client.py` | `generate` | Packages the images and prompt, sends them to the remote model, and waits for the final pictures. | Keeps the messy details of talking to a remote server separate from the main web app logic. |
| `flux_client.py` | `_poll_for_completion` | Repeatedly checks if the remote AI is done generating the image. | Image generation is slow. If we just waited normally, the connection would time out and crash. |
| `prompts.py` | `discover` & `get_prompt` | Scans the `prompts/` folder and reads the text files inside. | Allows team members to edit or add new AI instructions just by changing text files, without touching any code. |

## The Flux 9B model
- **Where it's loaded:** The model is not loaded locally. It runs entirely on a remote server at `http://35.224.54.129:5000`.
- **How it's called:** We talk to it via an HTTP POST request to its `/generate-multi` endpoint.
- **What goes in:** We send a text prompt and an array of two raw image files, along with optional settings like image width, height, and inference steps. 
- **What comes out:** It immediately replies with a `job_id`. We then use that ID to check its status until it finishes, at which point it gives us links to download the final PNG images.

## GCP-specific pieces
- **Hardcoded Model Endpoint:** In `flux_client.py`, there is a hardcoded IP address pointing to a Google Cloud Platform (GCP) virtual machine (`http://35.224.54.129:5000`). This exists because running the massive 9B parameter Flux model requires expensive GPUs, so it is hosted separately on Google Cloud to handle the heavy processing workload. There are currently no environment variables or deployment configs for this within the web server repository itself.

## Common gotchas / things that trip people up
- **Blocking the server:** The `flux_client.py` file uses a `while True:` loop with `time.sleep()` to wait for the model. Because Flask handles one request at a time by default, one user generating an image will completely lock up the server for everyone else until their image finishes (which can take up to 5 minutes).
- **Out of Memory crashes:** When a user uploads an image, `app.py` reads the entire file into memory at once (`f.read()`). If someone uploads massive multi-megabyte photos, the server might run out of memory and crash.
- **Fragile frontend parsing:** In `app.js`, the `extractImages` function blindly guesses the shape of the server's response. If the backend slightly changes how it names the output variables (e.g., `image` vs `images`), the pictures will just fail to show up on the screen without a clear error message.
