import pandas as pd
import seaborn as sns
import joblib
import random
class RandomForest:
    def __init__(self, n_trees=10, max_features=None, sample_size=None):
        self.n_trees = n_trees
        self.max_features = max_features
        self.sample_size = sample_size
        self.trees = []
    def fit(self, data, target_column):
        for _ in range(self.n_trees):
            sample_data = data.sample(n=self.sample_size or len(data), replace=True)
            features = sample_data.drop(columns=[target_column]).columns
            if self.max_features is not None:
                features = random.sample(list(features), self.max_features)
            tree_data = sample_data[features + [target_column]]
            tree = Tree()
            create_tree(tree, tree_data)
            self.trees.append(tree)
    def predict(self, data):
        predictions = []
        for tree in self.trees:
            tree_predictions = data.apply(lambda row: tree.predict(row), axis=1)
            predictions.append(tree_predictions)
        prediction_df = pd.DataFrame(predictions).T
        final_predictions = prediction_df.apply(lambda row: random.choice(row.mode()), axis=1)
        return final_predictions
def create_random_forest(data, target_column, n_trees=10, max_features=None, sample_size=None):
    rf = RandomForest(n_trees=n_trees, max_features=max_features, sample_size=sample_size)
    rf.fit(data, target_column)
    return rf
class Tree:
    def __init__(self, root=None):
        self.root = root
    def print_tree(self):
        if self.root != None:
            self.root.print_node()
    def add(self, new_node):
        if self.root is None:
            self.root = new_node
        elif new_node.condition_column == None:
            self.root.next.append(new_node)
        else:
            current_node = self.root
            i = 0
            while len(current_node.next) != 0:
                for item in current_node.next:
                    if item.condition_column == new_node.condition_column[i] and item.condition_value == \
                            new_node.condition_value[i]:
                        i = i + 1
                        current_node = item
                        break
                else:
                    break
            current_node.next.append(new_node)
    def predict(self, data):
        current_node = self.root
        while len(current_node.next) != 0:
            for item in current_node.next:
                if item.condition_column:
                    for column in item.condition_column:
                        try:
                            condition_index = item.condition_column.index(column)
                            if data[column] == item.condition_value[condition_index]:
                                current_node = item
                                break
                        except IndexError:
                            pass
            else:
                break
        return current_node.predict
class Node:
    def __init__(self, column_name="", gini=0, predict=None, nvalue=None, condition_column=None, condition_value=None,
                 next=[]):
        self.column_name = column_name
        self.gini = gini
        self.nvalue = nvalue
        self.predict = predict
        self.condition_column = condition_column
        self.condition_value = condition_value
        self.next = next
    def print_node_only(self, visited=None):
        print(f'Column Name: {self.column_name}')
        print(f'Gini: {self.gini}')
        print(f'Nvalue: {self.nvalue}')
        print(f'Predict: {self.predict}')
        print(f'Condition: {self.condition_column} = {self.condition_value}')
        print('Next Nodes:')
    def print_node(self, visited=None):
        if visited is None:
            visited = set()
        if id(self) in visited:
            return
        visited.add(id(self))
        print(f'Column Name: {self.column_name}')
        print(f'Gini: {self.gini}')
        print(f'Nvalue: {self.nvalue}')
        print(f'Predict: {self.predict}')
        print(f'Condition: {self.condition_column} = {self.condition_value}')
        print('Next Nodes:')
        if not self.next:
            print("  No child nodes.")
        else:
            for item in self.next:
                item.print_node(visited)
def gini(df_column, name):
    count_item = {}
    count_item_cate = {}
    cate_set = set({})
    l = len(df_column)
    giniIndex = {}
    gini = 0
    for r_age, cate in zip(df_column[name], df_column['review_class']):
        cate_set.add(cate)
        r_age = str(r_age)
        if r_age not in count_item:
            count_item[r_age] = 1
        else:
            count_item[r_age] = count_item[r_age] + 1
        if (str(r_age) + "," + str(cate)) not in count_item_cate:
            count_item_cate[(str(r_age) + "," + str(cate))] = 1
        else:
            count_item_cate[(str(r_age) + "," + str(cate))] = count_item_cate[(str(r_age) + "," + str(cate))] + 1
    for r_age in count_item:
        giniTmp = 0
        for cate in cate_set:
            if (str(r_age) + "," + str(cate)) in count_item_cate:
                giniTmp = giniTmp + (count_item_cate[(str(r_age) + "," + str(cate))] / count_item[r_age]) ** 2
        giniIndex[r_age] = (1 - giniTmp)
    for item in giniIndex:
        gini = gini + giniIndex[item] * (count_item[item] / l)
    return gini
def create_tree(tree, df, c_condition_column=None, c_condition_value=None, list_condition_column=None,
                list_condition_value=None):
    if list_condition_column is None:
        list_condition_column = []
    if list_condition_value is None:
        list_condition_value = []
    if len(df) == 1:
        new_node = Node(
            predict=df['review_class'].unique(),
            condition_column=list_condition_column + ([c_condition_column] if c_condition_column is not None else []),
            condition_value=list_condition_value + ([c_condition_value] if c_condition_value is not None else [])
        )
        tree.add(new_node)

    else:
        dem = 0
        for column in df:
            if column != 'review_class' and len(df[column].unique()) == 1:
                dem = dem + 1
        if dem == len(df.columns) - 1:
            new_node = Node(
                predict=df['review_class'].unique(),
                condition_column=list_condition_column + (
                    [c_condition_column] if c_condition_column is not None else []),
                condition_value=list_condition_value + ([c_condition_value] if c_condition_value is not None else [])
            )
            tree.add(new_node)
        else:
            for column in df:
                if column != 'review_class' and len(df[column].unique()) == 1:
                    df = df.drop(columns=[column])
            maxgini = -1
            maxgini_column = ""

            for column in df:
                if column != 'review_class' and len(df[column].unique()) != 1:
                    temgini = gini(df, column)
                    if temgini > maxgini:
                        maxgini = temgini
                        maxgini_column = column
            new_node = Node(
                column_name=maxgini_column,
                gini=maxgini,
                predict=df['review_class'].unique(),
                nvalue=df[maxgini_column].unique(),
                condition_column=list_condition_column + (
                    [c_condition_column] if c_condition_column is not None else []),
                condition_value=list_condition_value + ([c_condition_value] if c_condition_value is not None else [])
            )
            tree.add(new_node)
            for value in new_node.nvalue:
                create_tree(
                    tree,
                    df[df[maxgini_column] == value],
                    c_condition_column=maxgini_column,
                    c_condition_value=value,
                    list_condition_column=list_condition_column + (
                        [c_condition_column] if c_condition_column is not None else []),
                    list_condition_value=list_condition_value + (
                        [c_condition_value] if c_condition_value is not None else [])
                )
if __name__ == "__main__":
    df = pd.read_csv(r"D:\Project\Data Minning\Draft file\27_10.csv")
    target_column = 'review_class'
    rf = create_random_forest(df, target_column, n_trees=10, max_features=3, sample_size=int(len(df) * 0.8))
    new_data = pd.DataFrame([
        {'required_age': 17,
         'price': 0,
         'dlc_count': 2,
         'detailed_description': 3,
         'about_the_game': 1,
         'short_description': 1,
         'header_image': 1,
         'website': 1,
         'support_url': 1,
         'support_email': 0,
         'mac': 1,
         'linux': 1,
         'notes': 1,
         'supported_languages': 5,
         'full_audio_languages': 1,
         'packages': 1,
         'developers': 1,
         'publishers': 1,
         'categories': 6,
         'genres': 5,
         'screenshots': 1,
         'movies': 1,
         }
    ])
    predictions = rf.predict(new_data)
    print(f"Predictions: {predictions}")