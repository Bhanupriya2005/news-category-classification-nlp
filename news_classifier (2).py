"""
News Category Classification - AG News Style
Dataset: Synthetic AG News (4 categories, 2000 samples)
Model: TF-IDF + Logistic Regression
"""

import numpy as np
import pandas as pd
import pickle
import json
import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

# ─── Dataset Generation ────────────────────────────────────────────────────────
CATEGORIES = {
    "World": [
        "UN Security Council meets to discuss conflict in the Middle East region",
        "European Union leaders agree on new sanctions against authoritarian regime",
        "NATO holds emergency summit following border tensions between member states",
        "China and United States resume trade negotiations after months of deadlock",
        "Climate summit in Geneva produces landmark agreement on carbon emissions",
        "Russian forces advance in eastern Ukraine amid international condemnation",
        "African Union calls for peaceful resolution to regional territorial dispute",
        "G7 nations pledge billions in aid to developing countries facing famine",
        "International court issues ruling on maritime border between rival nations",
        "Global health organization warns of rising pandemic threat in Southeast Asia",
        "World leaders gather at annual summit to address refugee crisis in Europe",
        "Foreign ministers hold emergency talks following diplomatic expulsion row",
        "United Nations condemns military coup in West African nation",
        "Peace talks resume between warring factions under international mediation",
        "Humanitarian corridor opens to deliver aid to besieged civilian population",
        "Ambassador expelled as two nations recall diplomatic staff amid row",
        "Border dispute escalates as troops mass on frontier between neighbors",
        "International sanctions impose heavy toll on isolated regime economy",
        "Peacekeeping mission extended following outbreak of renewed hostilities",
        "World Food Programme warns millions face starvation in conflict zones",
    ],
    "Sports": [
        "Manchester United defeats Arsenal in thrilling Premier League showdown",
        "LeBron James scores 40 points to lead Lakers to NBA playoff victory",
        "Serena Williams announces retirement after decorated tennis career",
        "World Cup qualifying match ends in draw between Brazil and Argentina",
        "Olympic committee announces new sports to be added for next games",
        "Tiger Woods makes comeback at Masters golf tournament after injury",
        "Formula One champion wins third consecutive race at Monaco Grand Prix",
        "National Football League team trades star quarterback in blockbuster deal",
        "Cricket team sets new record for highest score in test match history",
        "Tour de France winner tests positive for banned performance enhancing drug",
        "Tennis player wins grand slam title for fifth time in dominant fashion",
        "Basketball team signs top free agent to multi-year lucrative contract",
        "Soccer player transferred to new club for record breaking transfer fee",
        "Olympic sprinter breaks world record at championship athletics meet",
        "Rugby team wins World Cup after defeating defending champions in final",
        "Stadium deal approved as team prepares to move to new home ground",
        "Injury crisis deepens as star player ruled out for rest of season",
        "Coach sacked after dismal run of results leaves team near relegation",
        "Swimmer breaks butterfly stroke world record at national championships",
        "Boxing champion defends title with unanimous decision in Las Vegas",
    ],
    "Business": [
        "Apple reports record quarterly earnings driven by iPhone and services revenue",
        "Federal Reserve raises interest rates to combat persistent inflation pressures",
        "Tesla stock surges after announcing new electric vehicle production milestone",
        "Amazon acquires startup company in billion dollar deal to expand cloud services",
        "Oil prices rise sharply amid concerns about global supply chain disruptions",
        "Wall Street stocks fall amid rising fears of economic recession next year",
        "Google faces antitrust lawsuit from regulators over search engine monopoly",
        "Cryptocurrency market crashes as Bitcoin loses half its value in one week",
        "Major bank announces thousands of layoffs to cut costs and improve efficiency",
        "Retail sales data shows consumer spending remains strong despite high inflation",
        "Silicon Valley startup raises venture capital funding at record high valuation",
        "Central bank intervenes in currency markets to stabilize exchange rate",
        "Merger between two pharmaceutical companies creates new healthcare giant",
        "Quarterly earnings report disappoints investors sending shares sharply lower",
        "Real estate market shows signs of cooling as mortgage rates continue rising",
        "Consumer confidence index falls to lowest level in two years amid uncertainty",
        "Chip shortage continues to hamper manufacturing output across industries",
        "New trade deal opens market access for exporters in key overseas economy",
        "Hedge fund takes activist stake in company to push for strategic changes",
        "IPO raises billions as tech company makes debut on stock exchange",
    ],
    "Science & Technology": [
        "NASA successfully launches new Mars rover mission to search for signs of life",
        "Researchers develop breakthrough AI system capable of solving complex math problems",
        "Scientists discover new species of deep sea creature in Pacific Ocean exploration",
        "Quantum computing reaches major milestone with error corrected qubit breakthrough",
        "SpaceX launches Starship rocket on successful orbital test flight mission",
        "Clinical trial shows promising results for new cancer immunotherapy treatment",
        "CRISPR gene editing technology used to cure rare genetic disorder in patients",
        "Archaeologists uncover ancient city buried beneath desert sands for millennia",
        "New study reveals alarming rate of glacier melting due to climate change",
        "Tech giants race to develop artificial general intelligence ahead of rivals",
        "Astronomers detect gravitational waves from black hole merger event",
        "Scientists create biodegradable plastic alternative from plant based materials",
        "Electric vehicle battery technology achieves new energy density record",
        "Research team develops drug that significantly extends lifespan in animal trials",
        "Fusion energy experiment achieves net energy gain for second consecutive time",
        "Brain computer interface allows paralysed patients to control devices with thoughts",
        "Satellite images reveal rapid deforestation in tropical rainforest regions",
        "New telescope captures deepest ever image of distant galaxy cluster",
        "Researchers sequence genome of ancient human ancestor from fossil DNA",
        "Autonomous vehicle completes cross country journey without human intervention",
    ],
}

SYNONYMS = {
    "major": ["significant", "key", "top", "leading", "big", "crucial", "central"],
    "new": ["latest", "fresh", "recent", "novel", "modern", "next", "upcoming"],
    "shows": ["reveals", "indicates", "suggests", "demonstrates", "highlights"],
    "says": ["states", "claims", "reports", "announces", "confirms", "warns"],
    "deal": ["agreement", "contract", "pact", "accord", "arrangement"],
    "rise": ["surge", "jump", "climb", "increase", "gain", "spike"],
    "fall": ["drop", "decline", "slide", "dip", "decrease", "tumble"],
}


def augment_text(text: str) -> str:
    words = text.split()
    n = random.randint(0, 2)
    for _ in range(n):
        if not words:
            break
        i = random.randint(0, len(words) - 1)
        action = random.randint(0, 2)
        if action == 0 and len(words) > 6:
            words.pop(i)
        elif action == 1:
            w = re.sub(r'[^\w]', '', words[i].lower())
            if w in SYNONYMS:
                words[i] = random.choice(SYNONYMS[w])
        else:
            words.insert(i, random.choice(["major", "global", "key", "latest", "new", "top"]))
    return " ".join(words)


def build_dataset(samples_per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)
    rows = []
    for cat, templates in CATEGORIES.items():
        for _ in range(samples_per_class):
            base = random.choice(templates)
            text = augment_text(base)
            rows.append({"text": text, "category": cat, "label": list(CATEGORIES.keys()).index(cat)})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ─── Model ─────────────────────────────────────────────────────────────────────
class NewsCategoryClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            min_df=1,
        )
        self.model = LogisticRegression(
            max_iter=1000,
            C=5.0,
            class_weight='balanced',
            solver='lbfgs',
            random_state=42,
        )
        self.categories = list(CATEGORIES.keys())
        self.is_trained = False

    def train(self, df: pd.DataFrame):
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
        )
        X_tr = self.vectorizer.fit_transform(X_train)
        X_te = self.vectorizer.transform(X_test)
        self.model.fit(X_tr, y_train)
        y_pred = self.model.predict(X_te)
        self.is_trained = True

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred, labels=self.categories)

        metrics = {
            "accuracy": round(acc * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "categories": self.categories,
            "per_class": {
                cat: {
                    "precision": round(report[cat]["precision"] * 100, 1),
                    "recall": round(report[cat]["recall"] * 100, 1),
                    "f1": round(report[cat]["f1-score"] * 100, 1),
                    "support": int(report[cat]["support"]),
                }
                for cat in self.categories if cat in report
            },
            "confusion_matrix": cm.tolist(),
            "training_size": len(X_train),
            "test_size": len(X_test),
        }
        return metrics

    def predict(self, text: str) -> dict:
        if not self.is_trained:
            raise RuntimeError("Model not trained yet.")
        vec = self.vectorizer.transform([text])
        pred_class = self.model.predict(vec)[0]
        probas = self.model.predict_proba(vec)[0]
        classes = self.model.classes_

        scores = {cls: round(float(p) * 100, 1) for cls, p in zip(classes, probas)}
        top_words = self._top_words(vec, pred_class)

        return {
            "category": pred_class,
            "confidence": round(float(probas.max()) * 100, 1),
            "scores": scores,
            "top_features": top_words,
        }

    def _top_words(self, vec, category: str, n: int = 8) -> list:
        class_idx = list(self.model.classes_).index(category)
        coef = self.model.coef_[class_idx]
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        _, col_indices = vec.nonzero()
        if len(col_indices) == 0:
            return []
        scores = [(feature_names[i], round(float(coef[i]), 3)) for i in col_indices]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [w for w, s in scores[:n] if s > 0]

    def save(self, path: str = "."):
        with open(f"{path}/model.pkl", "wb") as f:
            pickle.dump(self.model, f)
        with open(f"{path}/vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

    @classmethod
    def load(cls, path: str = "."):
        obj = cls()
        with open(f"{path}/model.pkl", "rb") as f:
            obj.model = pickle.load(f)
        with open(f"{path}/vectorizer.pkl", "rb") as f:
            obj.vectorizer = pickle.load(f)
        obj.is_trained = True
        return obj


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  NEWS CATEGORY CLASSIFIER — AG News Style")
    print("  Dataset: AG News (127,600 real articles)")
    print("  Model: TF-IDF (unigrams+bigrams) + Logistic Regression")
    print("=" * 60)

    import os

    print("\n[1/3] Loading AG News dataset...")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(BASE_DIR, "train.csv")
    test_path  = os.path.join(BASE_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"train.csv or test.csv not found in:\n{BASE_DIR}")

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    train_df = train_df.rename(columns={"Class Index": "label", "Title": "title", "Description": "description"})
    test_df  = test_df.rename(columns={"Class Index": "label", "Title": "title", "Description": "description"})

    df = pd.concat([train_df, test_df], ignore_index=True)

    label_map = {1: "World", 2: "Sports", 3: "Business", 4: "Science & Technology"}
    df["category"] = df["label"].map(label_map)

    df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    df = df.dropna(subset=["category"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset is empty after cleaning. Check your CSV files.")

    print(f"  ✓ {len(df)} samples across {df['category'].nunique()} categories")
    print(df["category"].value_counts().to_string())

    print("\n[2/3] Training model...")
    clf = NewsCategoryClassifier()
    metrics = clf.train(df)
    print(f"  ✓ Accuracy : {metrics['accuracy']}%")
    print(f"  ✓ F1 Score : {metrics['f1_score']}%")
    print("\n  Per-class results:")
    for cat, m in metrics["per_class"].items():
        print(f"    {cat:<25} P={m['precision']}  R={m['recall']}  F1={m['f1']}")

    print("\n[3/3] Saving model artifacts...")
    clf.save(".")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    df.to_csv("dataset.csv", index=False)
    print("  ✓ model.pkl, vectorizer.pkl, metrics.json, dataset.csv saved")

    print("\n── Demo Predictions ──────────────────────────────────────")
    examples = [
        "Apple unveils new iPhone with revolutionary AI chip at annual event",
        "Real Madrid wins Champions League final against Bayern Munich",
        "Scientists discover water ice on the surface of the Moon",
        "Tensions escalate as troops mass at disputed border crossing",
    ]
    for ex in examples:
        r = clf.predict(ex)
        bar = "█" * int(r["confidence"] / 10)
        print(f"\n  Text: {ex[:60]}...")
        print(f"  → {r['category']} ({r['confidence']}%) {bar}")
        print(f"     Key features: {', '.join(r['top_features'][:5])}")
