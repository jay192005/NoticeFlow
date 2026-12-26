import pickle

for path, label in [
    ("backend/app/ml_artifacts/semantic_notice_clf.pkl", "PRODUCTION"),
    ("ml/text_message_model/semantic_notice_clf.pkl", "ML TRAINING DIR"),
]:
    print("=== {} ({}) ===".format(label, path))
    with open(path, "rb") as f:
        meta = pickle.load(f)
    clf = meta["classifier"]
    for k, v in meta.items():
        if k != "classifier":
            print("  {}: {}".format(k, v))
    ctype = type(clf).__name__
    print("  classifier type: {}".format(ctype))
    params = clf.get_params()
    print("  classifier params: {}".format(params))
    print("")
