# explainability/explainer_factory.py
#
# Factory class to dynamically select explainability method.
# Used by runner.py to instantiate the right explainer at runtime.
#
# P3-E: similarity is now threaded through get_explainer() to all
# three explainer constructors so Euclidean runs are explained with
# the correct objective function.

class ExplainerFactory:
    """
    Factory class to dynamically select explainability method.

    Supported methods:
        - LIME
        - SHAP
        - RISE

    Usage:
        explainer = ExplainerFactory.get_explainer(
            method="lime",
            model=model,
            model_name="resnet",
            similarity="COSINE"
        )
    """

    SUPPORTED_METHODS = ["lime", "shap", "rise"]

    @staticmethod
    def get_explainer(method: str, model, model_name: str, similarity: str = "COSINE"):
        method = method.lower()

        if method not in ExplainerFactory.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported explainability method: {method}. "
                f"Choose from {ExplainerFactory.SUPPORTED_METHODS}"
            )

        # -------------------------------
        # LIME
        # -------------------------------
        if method == "lime":
            from explainability.lime_explainer import LimeSimilarityExplainer

            return LimeSimilarityExplainer(
                model=model,
                model_name=model_name,
                similarity=similarity
            )

        # -------------------------------
        # SHAP
        # -------------------------------
        elif method == "shap":
            from explainability.shap_explainer import ShapSimilarityExplainer

            return ShapSimilarityExplainer(
                model=model,
                model_name=model_name,
                similarity=similarity
            )

        # -------------------------------
        # RISE
        # -------------------------------
        elif method == "rise":
            from explainability.rise_explainer import RiseSimilarityExplainer

            return RiseSimilarityExplainer(
                model=model,
                model_name=model_name,
                similarity=similarity
            )
