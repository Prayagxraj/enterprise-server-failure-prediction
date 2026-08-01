"""Text log feature extraction."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class TextLogFeatureExtractor:
    """Extract TF-IDF features from error and crash logs."""

    GROUP_COLS = ["client_id", "datacenter_id", "server_id"]

    def __init__(self, max_features: int = 500):
        self.max_features = max_features
        self.error_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )
        self.crash_vectorizer = TfidfVectorizer(
            max_features=max_features // 2,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self._fitted = False

    def _prepare_text(self, logs: pd.DataFrame) -> pd.DataFrame:
        """Combine log messages per server."""
        if logs.empty:
            return pd.DataFrame(columns=self.GROUP_COLS + ["combined_text"])
        return (
            logs.groupby(self.GROUP_COLS)["message"]
            .apply(lambda x: " ".join(x.astype(str)))
            .reset_index(name="combined_text")
        )

    def fit(
        self,
        error_logs: pd.DataFrame,
        crash_logs: pd.DataFrame,
    ) -> TextLogFeatureExtractor:
        """Fit TF-IDF vectorizers on training logs."""
        error_texts = self._prepare_text(error_logs)
        crash_texts = self._prepare_text(crash_logs)

        if not error_texts.empty and error_texts["combined_text"].str.len().sum() > 0:
            self.error_vectorizer.fit(error_texts["combined_text"].fillna(""))
        if not crash_texts.empty and crash_texts["combined_text"].str.len().sum() > 0:
            self.crash_vectorizer.fit(crash_texts["combined_text"].fillna(""))

        self._fitted = True
        return self

    def transform(
        self,
        error_logs: pd.DataFrame,
        crash_logs: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform logs into TF-IDF feature matrix per server."""
        error_texts = self._prepare_text(error_logs)
        crash_texts = self._prepare_text(crash_logs)

        all_servers = pd.DataFrame(
            columns=self.GROUP_COLS
        )
        for df in [error_texts, crash_texts]:
            if not df.empty:
                all_servers = pd.concat(
                    [all_servers, df[self.GROUP_COLS]], ignore_index=True
                ).drop_duplicates()

        if all_servers.empty:
            return pd.DataFrame(columns=self.GROUP_COLS)

        error_merged = all_servers.merge(error_texts, on=self.GROUP_COLS, how="left")
        crash_merged = all_servers.merge(crash_texts, on=self.GROUP_COLS, how="left")

        error_features = self._vectorize(
            error_merged, self.error_vectorizer, "err"
        )
        crash_features = self._vectorize(
            crash_merged, self.crash_vectorizer, "crash"
        )

        # Log count features
        error_counts = (
            error_logs.groupby(self.GROUP_COLS).size().reset_index(name="error_log_count")
            if not error_logs.empty
            else pd.DataFrame(columns=self.GROUP_COLS + ["error_log_count"])
        )
        crash_counts = (
            crash_logs.groupby(self.GROUP_COLS).size().reset_index(name="crash_log_count")
            if not crash_logs.empty
            else pd.DataFrame(columns=self.GROUP_COLS + ["crash_log_count"]
            )
        )

        result = all_servers.copy()
        result = result.merge(error_counts, on=self.GROUP_COLS, how="left")
        result = result.merge(crash_counts, on=self.GROUP_COLS, how="left")
        result["error_log_count"] = pd.to_numeric(
            result["error_log_count"], errors="coerce"
        ).fillna(0.0)
        result["crash_log_count"] = pd.to_numeric(
            result["crash_log_count"], errors="coerce"
        ).fillna(0.0)

        if error_features is not None:
            result = result.merge(error_features, on=self.GROUP_COLS, how="left")
        if crash_features is not None:
            result = result.merge(crash_features, on=self.GROUP_COLS, how="left")

        feature_cols = [c for c in result.columns if c not in self.GROUP_COLS]
        numeric = result[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        return pd.concat([result[self.GROUP_COLS], numeric], axis=1)

    def fit_transform(
        self,
        error_logs: pd.DataFrame,
        crash_logs: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(error_logs, crash_logs).transform(error_logs, crash_logs)

    def _vectorize(
        self,
        merged: pd.DataFrame,
        vectorizer: TfidfVectorizer,
        prefix: str,
    ) -> pd.DataFrame | None:
        """Apply vectorizer and return feature dataframe."""
        if not hasattr(vectorizer, "vocabulary_") or not vectorizer.vocabulary_:
            return None

        texts = merged["combined_text"].fillna("").values
        matrix = vectorizer.transform(texts).toarray()
        feature_names = [f"{prefix}_{name}" for name in vectorizer.get_feature_names_out()]
        feat_df = pd.DataFrame(matrix, columns=feature_names)
        feat_df[self.GROUP_COLS] = merged[self.GROUP_COLS].values
        return feat_df
