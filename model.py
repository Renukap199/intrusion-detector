"""Train a Random Forest on NSL-KDD to separate normal traffic from attacks."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

COLUMNS = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot
num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations
num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count
serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate
srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate
dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate
dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate""".split()
TEXT = ["protocol_type", "service", "flag"]


def load(path):
    data = pd.read_csv(path, header=None, names=COLUMNS + ["label", "difficulty"])
    return data[COLUMNS], (data["label"] != "normal").astype(int)


def train():
    x_train, y_train = load("data/KDDTrain+.txt")
    x_test, y_test = load("data/KDDTest+.txt")
    encode = ColumnTransformer(
        [("text", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), TEXT)],
        remainder="passthrough")
    model = Pipeline([("encode", encode),
                      ("forest", RandomForestClassifier(n_estimators=100, random_state=42))])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    scores = {"Accuracy": accuracy_score(y_test, predicted),
              "Precision": precision_score(y_test, predicted),
              "Recall": recall_score(y_test, predicted)}
    names = TEXT + [c for c in COLUMNS if c not in TEXT]
    importance = pd.Series(model["forest"].feature_importances_, index=names).nlargest(10)
    return model, scores, confusion_matrix(y_test, predicted), importance, x_test


if __name__ == "__main__":
    _, scores, matrix, importance, _ = train()
    print(scores, matrix, importance, sep="\n")
