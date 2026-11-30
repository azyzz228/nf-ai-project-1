import argparse
import json
import string
from typing import Any, Counter
from nltk.corpus.reader.wordnet import math
from nltk.stem import PorterStemmer

from collections import Counter

import pickle

stemmer = PorterStemmer()

BM_K1 = 1.5
BM_B = 0.75

with open("./data/stopwords.txt", "r") as file:
    raw_stopwords = file.read().splitlines()

stopwords = set()

punctuation_table = str.maketrans("", "",string.punctuation)

for word in raw_stopwords:
    word = word.lower()
    word = word.translate(punctuation_table)
    stopwords.add(word)

def search(query: str, limit = 10):
    build_command()

    idx = InvertedIndex()
    idx.load()

    top_scores: dict[int, float] = idx.bm25_search(query, limit)

    index: float = 1
    for id, score in top_scores.items():
        print(f"{index}. ({id}) {idx.docmap[id]['title']} - Score: {score:.2f}")
        index += 1

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build InvertedIndex")

    tf_parser = subparsers.add_parser("tf", help="Get the Term frequency for the term in document")
    tf_parser.add_argument("document_id", type=int, help="Document id")
    tf_parser.add_argument("term", type=str, help="Term")

    idf_parser = subparsers.add_parser("idf", help="Inverted document frequency")
    idf_parser.add_argument("term", type=str, help="Term")

    tf_idf = subparsers.add_parser("tfidf", help="Get the Term frequency for the term in document")
    tf_idf.add_argument("document_id", type=int, help="Document id")
    tf_idf.add_argument("term", type=str, help="Term")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given term")
    bm25_tf_parser.add_argument("document_id", type=int, help="Document id")
    bm25_tf_parser.add_argument("term", type=str, help="Term")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM_K1, help="Tunable K1")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM_B, help="Tunable b parameter")

    bm25search = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            # print the search query here
            print(f"Searching for: {args.query}")

            idx = InvertedIndex()
            idx.load()

            tokenized_query = tokenize_text(args.query, stopwords, stemmer)

            result_ids: set[int] = set()

            for w in tokenized_query:
                ids = idx.get_documents(w)

                for i in ids:
                    result_ids.add(i)
                    if len(result_ids) >= 5:
                        break

            for id in result_ids:
                movie = idx.docmap[id]

                print(f"{movie["title"]} {movie["id"]}")

        case "build":
            build_command()

        case "tf":
            idx = InvertedIndex()
            idx.load()

            document_id: int = args.document_id
            term: str = get_single_token(args.term)
            print(idx.get_tf(document_id, term))

        case "idf":
            idx = InvertedIndex()
            idx.load()

            term = get_single_token(args.term)

            total_documents_count = len(idx.docmap.keys())
            term_match_document_count = len(idx.index.get(term, []))

            idf_score: float = math.log( (total_documents_count + 1) / (term_match_document_count + 1))

            print(f"Inverse document frequency of '{args.term}': {idf_score:.2f}")

        case "tfidf":
            idx = InvertedIndex()
            idx.load()

            document_id: int = args.document_id
            term = get_single_token(args.term)

            tf = idx.get_tf(document_id, term)

            total_documents_count = len(idx.docmap.keys())
            term_match_documents_count = len(idx.index[term])
            idf = math.log( (total_documents_count + 1) / (term_match_documents_count + 1))

            tf_idf = tf * idf
            print(f"TF-IDF score of '{args.term}' in document '{args.document_id}': {tf_idf:.2f}")

        case "bm25idf":
            bm25idf = get_bm25idf_score(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            bm25tf = get_bm25tf_score(args.document_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.document_id}': {bm25tf:.2f}")

        case "bm25search":
            idx = InvertedIndex()
            idx.load()

            top_scores: dict[int, float] = idx.bm25_search(args.query, 5)

            index: float = 1
            for id, score in top_scores.items():
                print(f"{index}. ({id}) {idx.docmap[id]['title']} - Score: {score:.2f}")
                index += 1

        case _:
            parser.print_help()

def build_command():
    idx = InvertedIndex()
    idx.build()
    idx.save()
    # return idx.get_documents("merida")


class InvertedIndex:
    def __init__(self):
        self.index: dict[str, set[int]] = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths: dict[int, int] = {}

    def __add_document(self, doc_id: int, text: str):
        tokens: list[str] = tokenize_text(text, stopwords, stemmer)

        self.term_frequencies[doc_id] = Counter(tokens)

        self.doc_lengths[doc_id] = len(tokens)

        for t in tokens:
            if t in self.index:
                self.index[t].add(doc_id)
            else:
                self.index[t] = set([doc_id])

    def get_documents(self, term: str) -> list[int]:
        return sorted(self.index.get(term, []))

    def get_tf(self, doc_id: int, term: str) -> int:
        counter = self.term_frequencies[doc_id]
        return counter[term]

    def __get_avg_doc_length(self) -> float:
        if len(self.doc_lengths.keys()) < 1:
            return 0.0
        else:
            total_value_lenght: int = 0
            count: int = 0

            for i in self.doc_lengths.values():
                total_value_lenght += i
                count += 1

            return total_value_lenght / count

    def get_bm25_idf(self, term: str) -> float:
        N = len(self.docmap.keys())
        df = len(self.index.get(term, []))

        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        return idf


    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM_K1, b: float = BM_B) -> float:
        tf = self.get_tf(doc_id, term)
        length_norm: float = 1.0

        if b == 0:
            length_norm = 1.0
        else:
            length_norm = 1 -b + b * (self.doc_lengths.get(doc_id, 0) / self.__get_avg_doc_length())

        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)

        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int) -> dict[int, float]:
        query_tokenized: list[str] = tokenize_text(query, stopwords, stemmer)
        document_scores: dict[int, float] = {}

        for doc_id in self.docmap.keys():
            total_score: float = 0.0

            for term in query_tokenized:
                score = self.bm25(doc_id, term)
                total_score += score

            document_scores[doc_id] = total_score

        top_scores = dict(
            sorted(document_scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        )

        return top_scores

    def build(self):
        data = load_movies()

        for movie in data:
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']} {movie['genres']}")
            self.docmap[movie["id"]] = movie

    def save(self) -> None:
        with open("./data/index.pkl", "wb") as file:
            pickle.dump(self.index, file)

        with open("./data/docmap.pkl", "wb") as file:
            pickle.dump(self.docmap, file)

        with open("./data/term_frequencies.pkl", "wb") as file:
            pickle.dump(self.term_frequencies, file)

        with open("./data/doc_lengths.pkl", "wb") as file:
            pickle.dump(self.doc_lengths, file)

    def load(self) -> None:
        try:
            with open("./data/index.pkl", "rb") as file:
                self.index = pickle.load(file)
        except FileNotFoundError:
            raise RuntimeError("File for index.pkl not Found")

        try:
            with open("./data/docmap.pkl", "rb") as file:
                self.docmap = pickle.load(file)
        except FileNotFoundError:
            raise RuntimeError("docmap.pkl not Found")

        try:
            with open("./data/term_frequencies.pkl", "rb") as file:
                self.term_frequencies = pickle.load(file)
        except FileNotFoundError:
            raise RuntimeError("term_frequencies.pkl not Found")

        try:
            with open("./data/doc_lengths.pkl", "rb") as file:
                self.doc_lengths = pickle.load(file)
        except FileNotFoundError:
            raise RuntimeError("doc_lengths.pkl not Found")


def get_bm25idf_score(term: str) -> float:
    idx = InvertedIndex()
    idx.load()

    tokenized_term = get_single_token(term)

    return idx.get_bm25_idf(tokenized_term)

def get_bm25tf_score(doc_id: int, term: str, k1: float, b: float) -> float:
    idx = InvertedIndex()
    idx.load()

    tokenized_term = get_single_token(term)

    return idx.get_bm25_tf(doc_id, tokenized_term, k1, b)

def load_movies():
    with open("./data/films.json", "r") as db:
        data = json.load(db)

    return data


def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False

def tokenize_text(text: str, stopwords, stemmer: PorterStemmer) -> list[str]:
    punctuation_table = str.maketrans("", "",string.punctuation)
    text = text.lower()
    # Remove punctuation
    text = text.translate(punctuation_table)

    # tokenization
    text_split: list[str] = text.split()

    result: list[str] = []
    for q in text_split:
        if q not in stopwords:
            result.append(stemmer.stem(q))

    return result

def get_single_token(term: str) -> str:
    tokenized_term = tokenize_text(term, stopwords, stemmer)

    if len(tokenized_term) > 1:
        raise RuntimeError("Expected single term got more than that")

    return tokenized_term[0]

if __name__ == "__main__":
    main()
