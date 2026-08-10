# Automatic Flux Virtual Try-On

This Flask application takes two uploads:

1. A source photo of a person.
2. A garment or complete outfit reference.

The application automatically classifies both images, chooses an edit scope,
builds a category/subcategory-specific prompt, sends the images to the remote
Flux service, and displays the generated try-on. The user does not select a
category or write a prompt.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

The first generation loads the local SigLIP classifier and can take longer
than later requests.

## Automatic pipeline

`POST /api/generate` performs the following work:

1. Requires `image_a` (person) and `image_b` (garment/outfit).
2. Validates, applies EXIF orientation, converts, and safely downsizes both
   images to real RGB PNG data.
3. Classifies Image 1 with person/outfit language.
4. Separately classifies Image 2 with flat-lay, catalog, mannequin, and modeled
   reference language.
5. Routes Image 2 to an upper-garment, lower-garment, or full-outfit edit.
6. Builds a prompt with explicit image roles, subtype details, preservation
   rules, source-garment cleanup, and realistic clothing integration.
7. Chooses generation dimensions from the person photo's aspect ratio.
8. Submits the request, polls the remote job, downloads the result, and returns
   it to the browser.

Low-confidence labels do not become visual truth. They are used only for edit
scope, while the generated prompt tells Flux to follow visible evidence in the
reference image.

After generation, the UI reports:

- Image 1 classification, confidence score, and classifier inference time.
- Image 2 classification, confidence score, and classifier inference time.
- Flux inference time when reported by the server; otherwise the measured
  queue-plus-inference wait.
- Overall AI inference time, calculated without image upload or download time.

## Supported target taxonomy

Upper garments:

- T-shirt
- Shirt or blouse
- Sweater
- Hoodie
- Jacket
- Coat
- Blazer
- Kurta

Lower garments:

- Trousers
- Jeans
- Casual pants or chinos
- Joggers
- Shorts
- Skirt
- Shalwar

Full outfits:

- Dress
- Gown
- Jumpsuit
- Suit
- Shalwar kameez
- Shirt and bottom outfit
- T-shirt and bottom outfit
- Blazer and trousers outfit
- Activewear outfit

The definitions, role-specific classifier phrases, and prompt detail focus live
in `clothing_taxonomy.py`.

## Main files

- `app.py`: upload validation, preprocessing, automatic routing, and Flask API.
- `clothing_taxonomy.py`: categories, subcategories, and visual attributes.
- `clothing_classifier.py`: cached role-aware SigLIP classifier.
- `dynamic_prompts.py`: compositional virtual try-on prompt builder.
- `flux_client.py`: remote generation submission, polling, and download.
- `templates/index.html`: two-upload user interface.
- `static/app.js`: upload previews, request handling, and result rendering.
- `tests/test_automatic_routing.py`: taxonomy, prompts, classifier roles, and
  automatic API tests.

## API notes

The remote generation service is configured in `flux_client.py`. The client
sends repeated multipart `images` fields in this fixed order:

1. Source person.
2. Clothing reference.

Generation defaults are explicit and reproducible:

- 1 output image
- 30 inference steps
- guidance scale 7.5
- aspect-ratio-aware width and height
- server-selected seed unless one is supplied through the API

Optional numeric overrides are range-validated by `app.py`.

## Quality limitations

Prompt engineering improves routing, garment detail instructions, and old
clothing cleanup, but text alone cannot guarantee pixel-exact identity or
garment transfer. Robust face locking, body parsing, pose control, occlusion
handling, and exact logo/texture transfer require support from the remote model
or additional masks and conditioning.

Accuracy should be calibrated with real person/reference/result examples and
fixed-seed comparisons. The included tests verify routing logic; they do not
measure visual generation quality.

## Tests

Run the automatic workflow tests without loading the real model or calling the
remote service:

```bash
python -B -m unittest discover -s tests -p "test_automatic_routing.py" -v
```
