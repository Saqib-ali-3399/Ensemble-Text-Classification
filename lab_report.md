# Lab No. 8: Ensemble Learning for Text Classification

## Objective

After completing this lab, students will be able to:

- Understand ensemble learning concepts.
- Implement Voting Classifier, Bagging, and Boosting.
- Compare ensemble models with individual models.
- Analyze performance improvements using standard evaluation metrics.

## Theory

Ensemble learning combines multiple machine learning models to produce a stronger final model. Instead of depending on one classifier, ensemble methods use the combined decisions of several classifiers.

### Voting Classifier

A voting classifier combines predictions from multiple models. In hard voting, the final class is selected by majority vote.

### Bagging

Bagging trains multiple models on different random samples of the training data. Random Forest is a popular bagging method that combines many decision trees.

### Boosting

Boosting trains models sequentially. Each new model focuses more on examples that previous models classified incorrectly. AdaBoost is a common boosting algorithm.

## Methodology

1. Load a labeled text dataset.
2. Convert text into numerical features using TF-IDF.
3. Train individual classifiers:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear SVM
4. Train ensemble classifiers:
   - Voting Classifier
   - Random Forest
   - AdaBoost
5. Compare models using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion matrix

## Expected Result

Ensemble models often improve stability and generalization. Voting can perform well when individual models make different types of errors. Random Forest and AdaBoost can also improve performance, although for text data, linear models and Naive Bayes are often very strong baselines.

## Conclusion

This lab shows how ensemble learning can be applied to text classification. The UI makes it easy to compare model behavior and understand when ensembles improve over individual classifiers.
