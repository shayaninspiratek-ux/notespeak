# Put NoteSpeak on GitHub and make it a public website

GitHub stores the files. GitHub Pages (free) turns the `docs` folder into a website with its own link.

## 1. Create the repository
1. Sign in at https://github.com (create a free account if you do not have one).
2. Click **+** (top right) > **New repository**.
3. Name it `notespeak`. Choose **Public**. Leave everything else empty. Click **Create repository**.

## 2. Upload the files
1. On the new repository page click **uploading an existing file**.
2. Open `Documents\NoteSpeak` on your computer. Select everything inside it **except** `my_photos`
   and `_old_version`, and drag it into the browser. Folders keep their structure.
3. Wait until all files are listed, write "First version" in the message box, click **Commit changes**.

## 3. Turn on the website
1. In the repository go to **Settings** > **Pages**.
2. Under "Build and deployment" set Source to **Deploy from a branch**.
3. Choose branch **main**, folder **/docs**, and click **Save**.
4. After one or two minutes the page shows your link: `https://YOUR-USERNAME.github.io/notespeak/`

Open that link on a phone, tablet or computer. The first visit downloads about 20 MB (the model and
its runtime), then it is quick.

## Before you publish
- Do not upload `my_photos`. It can contain your hands, face or room.
- Do not upload the training photos. They belong to the dataset author (see `CREDITS.md`).
- Keep `CREDITS.md` in the repository.
- Never upload a `.env` file or API keys (NoteSpeak does not use any).

## Updating later
Open the file's folder on GitHub > **Add file** > **Upload files**, drop the new version, commit.
A new model means replacing `docs/model/notespeak.onnx` and `docs/model/labels.json`.
