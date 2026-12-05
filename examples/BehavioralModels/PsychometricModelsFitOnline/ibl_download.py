import io
import os
import tempfile
import urllib.request
import zipfile

import numpy as np

data_url = "https://ndownloader.figshare.com/files/21623715"
subject = "CSHL_003"
output_path = os.path.join("datasets", f"{subject}.csv")


def load(archive, name):
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False).ravel()


with tempfile.TemporaryDirectory() as directory:
    archive_path = os.path.join(directory, "ibl-behavior-data.zip")
    print(f"Downloading {data_url}")
    urllib.request.urlretrieve(data_url, archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        # Files are stored as {lab}/Subjects/{subject}/{date}/{number}/alf/_ibl_trials.{name}.npy
        sessions = {}
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) == 8 and parts[3] == subject and parts[7].endswith(".npy"):
                field = parts[7][len("_ibl_trials."):-len(".npy")]
                sessions.setdefault((parts[4], parts[5]), {})[field] = name

        rows = []
        for session, key in enumerate(sorted(sessions)):
            files = sessions[key]
            choice = load(archive, files["choice"])
            contrast_left = np.nan_to_num(load(archive, files["contrastLeft"]))
            contrast_right = np.nan_to_num(load(archive, files["contrastRight"]))
            feedback = load(archive, files["feedbackType"])

            # A choice of -1 reports the stimulus on the right, 1 on the left, and 0 is a trial without a response
            responded = choice != 0
            trial = np.arange(len(choice))
            rows.append(np.column_stack([
                np.full(responded.sum(), session),
                trial[responded],
                contrast_left[responded],
                contrast_right[responded],
                choice[responded] == -1,
                feedback[responded] == 1,
                session + trial[responded] / len(choice),
            ]))

os.makedirs(os.path.dirname(output_path), exist_ok=True)
np.savetxt(
    output_path,
    np.concatenate(rows),
    fmt="%g",
    delimiter=",",
    header="session,trial,contrast_left,contrast_right,choice_right,rewarded,elapsed_sessions",
    comments="",
)
print(f"Saved {sum(len(r) for r in rows)} trials from {len(rows)} sessions to {output_path}")
