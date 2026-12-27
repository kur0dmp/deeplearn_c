# assignment 2

nurdaulet mukhamedin and damil damir

open this folder in vs code. install the python and jupyter extensions and select the project environment. use python 3.12.

```
python -m pip install -r requirements.txt
python -m pip install ipykernel
```

run notebooks 01 to 05 in order. keep `retrain = False` to use the saved runs. the notebooks show the training records and run the saved detectors on local files. task 3 covers five benign links only. the instructor case files are separate.

## score a file

```
python predict.py benign.csv results/benign_scored.csv
python predict.py results/blocks.csv results/blocks_scored.csv
```

use a csv with a `url` column or an `events` column. separate event ids with spaces, as in `E5 E22 E5`. the script adds a score and an alert. class 1 means phishing or an anomaly.

## repeat training

save the [url dataset](https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip) as `urls.zip` and the [hdfs dataset](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1) as `logs.zip` one folder above the project. you can also set `A2_DATA` to the folder with both archives. use a separate copy if you want to keep the original outputs.

```
python baseline.py
python train.py
python logs.py
```

run the notebooks again to refresh the tables. see appendix b for the screenshot split and ai disclosure.

## HDFS anomaly detection (Tasks 4 and 5)

Of 22,500 test blocks, 858 had event sequences absent from training. The GRU achieved an average precision (AP) of 0.97388 on these blocks and 0.99172 on the full test set.

**Event order.** Shuffling only the events retained by the model preserved their counts but cut AP to 0.05039. This drop shows that the GRU relied heavily on event order. Shuffling full sequences before truncation yielded an AP of 0.04941.

**Missed anomaly.** Block `blk_8486131247779487439` scored 0.35162, below the alert threshold of 0.91464. Its final event, `E20` (a block deletion error), was event 29. The encoder kept only the first 28 events, so the GRU never saw the error. We did not test whether including it would have triggered an alert.

**Alert forecast.** The GRU raised 650 alerts (645 true positives and 5 false positives) across 22,500 test blocks. At the same alert rate, we expect about 289 alerts per 10,000 blocks.
