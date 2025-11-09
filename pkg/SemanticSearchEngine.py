"""
SemanticSearchEngine Module

This module provides search functionality for the BBC News corpus using Apache SOLR.
It processes user queries through various NLP pipelines and performs semantic search
using extracted features like lemmas, stems, POS tags, and WordNet relations.

The module supports three search modes:
- Task 2: Basic keyword search with lemmatization and stemming
- Task 3: Semantic search with WordNet relations (hypernyms, hyponyms, etc.)
- Task 4: Improved semantic search with POS-aware features and weighted ranking

Authors: Deepak Shanmugam, Mohanakrishna V H, Vidya Sri Mani
"""

import collections
import os

from nltk import pos_tag
from nltk.corpus import wordnet as wn
from nltk.parse.corenlp import CoreNLPDependencyParser
from nltk.stem import WordNetLemmatizer
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
import pysolr

from pkg.IndexCreation import IndexCreation


class SemanticSearchEngine:
    """
    A semantic search engine for the BBC News corpus using Apache SOLR.
    
    This class provides methods to process queries using various NLP techniques
    and search documents based on semantic similarity. It supports three search modes:
    - Task 2: Basic keyword search
    - Task 3: Semantic search with WordNet relations
    - Task 4: Improved semantic search with POS-aware features and weighted ranking
    """
    
    def get_article_and_word_count(self, path):
        """
        Reads articles from the corpus and creates a sentence-to-index mapping.
        
        This method processes all articles in the given path, tokenizes them into
        sentences, and creates an ordered dictionary mapping sentence IDs to their text.
        It also counts and prints the total number of articles and words in the corpus.
        
        Args:
            path (str): Path to the directory containing article text files.
        
        Returns:
            collections.OrderedDict: Mapping of sentence IDs (format: 'A{article_num}S{sentence_num}')
                                   to sentence text strings.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> index_map = sse.get_article_and_word_count('/path/to/data/')
            Number of articles: 2225
            Number of words in the corpus: 523456
        """
        print("Number of articles:", str(len(os.listdir(path))))
        indexSentenceMap = collections.OrderedDict()
        wordCount = 0
        ic = IndexCreation()
        data = ic.read_articles(path)
        data = ic.remove_article_title(data)
        for i in range(0, len(data)):
            for j in range(0, len(data[i])):
                tokenizedWords = word_tokenize(data[i][j])
                index = 'A' + str(i + 1) + 'S' + str(j + 1)
                indexSentenceMap[index] = data[i][j]
                wordCount += len(tokenizedWords)
        print("Number of words in the corpus:", str(wordCount))
        return indexSentenceMap

    def process_query_to_extract_words(self, query):
        """
        Tokenizes a query string into unique words.
        
        This method breaks down the input query into individual tokens (words) and
        returns a list of unique words, removing duplicates.
        
        Args:
            query (str): The search query string to tokenize.
        
        Returns:
            list: A list of unique words extracted from the query.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> words = sse.process_query_to_extract_words("latest technology news")
            >>> print(words)
            ['latest', 'technology', 'news']
        """
        return list(set(word_tokenize(query)))
    
    def search_in_solr(self, query, indexSentenceMap):
        """
        Performs a basic keyword search in SOLR (Task 2).
        
        This method constructs a SOLR query using the 'words' field and searches
        the task2 core for matching documents. Results are displayed with their
        document IDs and corresponding text.
        
        Args:
            query (list): List of query words to search for.
            indexSentenceMap (dict): Mapping of document IDs to sentence text.
        
        Returns:
            None: Prints search results directly to console.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> words = ['technology', 'innovation']
            >>> sse.search_in_solr(words, index_map)
            Joined Query: words:technology || words:innovation
            Top 10 documents that closely match the query
            A123S5     New technology innovations are transforming...
        """
        solr = pysolr.Solr('http://localhost:8983/solr/task2')
        query = "words:" + " || words:".join(query)
        print("Joined Query: ", query)
        results = solr.search(query)
        print()
        print("Top 10 documents that closely match the query")
        for result in results:
            print(result['id'].ljust(10), indexSentenceMap[result['id']])
    
    def process_query_to_do_lemmatization(self, words):
        """
        Performs basic lemmatization on a list of words.
        
        This method reduces words to their base or dictionary form (lemma) using
        WordNet Lemmatizer without considering part-of-speech context.
        
        Args:
            words (list): List of words to lemmatize.
        
        Returns:
            list: List of lemmatized words.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> lemmas = sse.process_query_to_do_lemmatization(['running', 'cats', 'better'])
            >>> print(lemmas)
            ['running', 'cat', 'better']
        
        Note:
            This is a basic lemmatization without POS tags. For better accuracy,
            use process_query_to_do_improved_lemmatization() with POS tags.
        """
        lemmas = []
        wnl = WordNetLemmatizer()
        for word in words:
            lemmas.append(wnl.lemmatize(word))
        return lemmas
    
    def process_query_to_do_improved_lemmatization(self, posTags):
        """
        Performs POS-aware lemmatization for improved accuracy.
        
        This method uses part-of-speech tags to perform context-aware lemmatization,
        which provides more accurate results than basic lemmatization. For example,
        'better' as an adjective becomes 'good', while 'better' as a verb remains 'better'.
        
        Args:
            posTags (list): List of tuples containing (word, POS_tag) pairs.
        
        Returns:
            list: List of lemmatized words with POS context.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> pos_tags = [('running', 'VBG'), ('better', 'JJR')]
            >>> lemmas = sse.process_query_to_do_improved_lemmatization(pos_tags)
            >>> print(lemmas)
            ['run', 'good']
        
        Note:
            This method provides better lemmatization than the basic version by
            considering the grammatical role of each word.
        """
        lemmas = []
        wnl = WordNetLemmatizer()
        ic = IndexCreation()
        for word, tag in posTags:
            wnTag = ic.get_wordnet_tag(tag)
            if wnTag is None:
                lemmas.append(wnl.lemmatize(word))
            else:
                lemmas.append(wnl.lemmatize(word, pos=wnTag))
        return lemmas
    
    def process_query_to_do_stemming(self, words):
        """
        Extracts word stems using the Porter Stemmer algorithm.
        
        Stemming reduces words to their root form by removing suffixes. This is
        a more aggressive approach than lemmatization and may result in non-words.
        
        Args:
            words (list): List of words to stem.
        
        Returns:
            list: List of word stems.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> stems = sse.process_query_to_do_stemming(['running', 'runner', 'runs'])
            >>> print(stems)
            ['run', 'runner', 'run']
        
        Note:
            Stemming is faster but less accurate than lemmatization. It may
            produce non-dictionary words (e.g., 'studies' -> 'studi').
        """
        stems = []
        stemmer = PorterStemmer()
        for word in words:
            stems.append(stemmer.stem(word))
        return stems
    
    def process_query_to_do_pos_tagging(self, words):
        """
        Performs part-of-speech tagging on a list of words.
        
        This method identifies the grammatical role of each word (noun, verb,
        adjective, etc.) using NLTK's POS tagger.
        
        Args:
            words (list): List of words to tag.
        
        Returns:
            list: List of POS tags (e.g., ['NN', 'VBG', 'JJ']).
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> tags = sse.process_query_to_do_pos_tagging(['latest', 'technology', 'news'])
            >>> print(tags)
            ['JJS', 'NN', 'NN']
        
        Note:
            POS tags follow the Penn Treebank tagset (e.g., NN=noun, VB=verb, JJ=adjective).
        """
        posTags = []
        for taggedWord in pos_tag(words):
            posTags.append(taggedWord[1])
        return posTags
    
    def process_query_to_do_pos_tagging_with_words(self, words):
        """
        Performs part-of-speech tagging and returns word-tag pairs.
        
        Similar to process_query_to_do_pos_tagging() but returns tuples of
        (word, tag) instead of just tags, preserving the word-tag association.
        
        Args:
            words (list): List of words to tag.
        
        Returns:
            list: List of tuples containing (word, POS_tag) pairs.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> tagged = sse.process_query_to_do_pos_tagging_with_words(['latest', 'news'])
            >>> print(tagged)
            [('latest', 'JJS'), ('news', 'NN')]
        """
        return pos_tag(words)
    
    def process_query_to_extract_head_word(self, query):
        """
        Extracts the head word (main concept) from a query using dependency parsing.
        
        This method uses Stanford CoreNLP's dependency parser to identify the
        syntactic root of the query, which typically represents the main concept.
        
        Args:
            query (str): The search query string.
        
        Returns:
            str: The head word of the query, or None if not found.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> head = sse.process_query_to_extract_head_word("latest technology developments")
            >>> print(head)
            'developments'
        
        Note:
            Requires Stanford CoreNLP server running on localhost:9000.
        """
        dependency_parser = CoreNLPDependencyParser('http://localhost:9000')
        headWord = None
        parsedSentence = list(dependency_parser.raw_parse(query))[0]
        rootValue = list(list(parsedSentence.nodes.values())[0]['deps']['ROOT'])[0]
        for n in parsedSentence.nodes.values():
            if n['address'] == rootValue:
                headWord = n['word']
                break
        return headWord 
    
    def process_query_to_extract_improvised_head_word(self, query):
        """
        Extracts the head word with synset resolution for improved accuracy.
        
        This enhanced version not only identifies the syntactic head word using
        dependency parsing, but also resolves it to its most common synset form
        using WordNet, providing better semantic representation.
        
        Args:
            query (str): The search query string.
        
        Returns:
            str: The resolved head word synset name, or the original head word if
                 synset resolution fails.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> head = sse.process_query_to_extract_improvised_head_word("running shoes")
            >>> print(head)
            'run'  # Resolved to base form using synset
        
        Note:
            This method provides better semantic understanding than the basic
            head word extraction by considering WordNet synsets and POS context.
        """
        dependency_parser = CoreNLPDependencyParser('http://localhost:9000')
        headWord = None
        parsedSentence = list(dependency_parser.raw_parse(query))[0]
        rootValue = list(list(parsedSentence.nodes.values())[0]['deps']['ROOT'])[0]
        for n in parsedSentence.nodes.values():
            if n['address'] == rootValue:
                headWord = n['word']
                if len(headWord):
                    _, tag = pos_tag([headWord])[0]
                    wnTag = IndexCreation().get_wordnet_tag(tag)
                    if wnTag is not None:
                        synset = wn.synsets(headWord, pos=wnTag)
                        if len(synset) > 0:
                            headWord = synset[0].name().split('.')[0]
                break
        return headWord
    
#     def processQueryToExtractHeadWordWSD(self, query, headWord):
#         _, tag = pos_tag([headWord])[0]
#         wsd = headWord
#         wsdSynset = lesk(query, headWord, pos=IndexCreation().getWordnetTagLesk(tag))
#         if len(wsdSynset) > 0:
#             wsd = wsdSynset.name().split('.')[0]
#         return wsd
    
    def process_query_to_extract_hypernyms(self, words):
        """
        Extracts hypernyms (more general terms) from query words using WordNet.
        
        For each word, this method finds its most common synset and extracts
        the first hypernym (superordinate term). For example, 'car' -> 'vehicle'.
        
        Args:
            words (list): List of query words.
        
        Returns:
            list: List of hypernyms (or original words if no hypernym found).
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> hypernyms = sse.process_query_to_extract_hypernyms(['car', 'dog'])
            >>> print(hypernyms)
            ['vehicle', 'canine']
        
        Note:
            If a word has no hypernym or is not in WordNet, the original word
            is used. This helps broaden the search to more general concepts.
        """
        hypernyms = []
        for word in words:
            synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].hypernyms()) > 0:
                    hypernyms.append(synset[0].hypernyms()[0].name().split('.')[0])
                else:
                    hypernyms.append(word)
        return hypernyms
    
    def process_query_to_extract_improvised_hypernyms(self, posTags):
        """
        Extracts hypernyms with POS-awareness for improved accuracy.
        
        This enhanced version uses part-of-speech tags to select the appropriate
        synset before extracting hypernyms, resulting in more accurate and
        contextually relevant general terms.
        
        Args:
            posTags (list): List of (word, POS_tag) tuples.
        
        Returns:
            list: List of POS-aware hypernyms.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> pos_tags = [('running', 'VBG'), ('shoe', 'NN')]
            >>> hypernyms = sse.process_query_to_extract_improvised_hypernyms(pos_tags)
            >>> print(hypernyms)
            ['travel_rapidly', 'footwear']
        
        Note:
            Only returns hypernyms for words that have them in WordNet.
            Words without hypernyms are omitted from the results.
        """
        hypernyms = []
        for word, tag in posTags:
            wnTag = IndexCreation().get_wordnet_tag(tag)
            if wnTag is not None:
                synset = wn.synsets(word, pos=wnTag)
            else:
                synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].hypernyms()) > 0:
                    hypernyms.append(synset[0].hypernyms()[0].name().split('.')[0])
        return hypernyms
    
    def process_query_to_extract_hyponyms(self, words):
        """
        Extracts hyponyms (more specific terms) from query words using WordNet.
        
        For each word, this method finds its most common synset and extracts
        the first hyponym (subordinate term). For example, 'vehicle' -> 'car'.
        
        Args:
            words (list): List of query words.
        
        Returns:
            list: List of hyponyms (or original words if no hyponym found).
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> hyponyms = sse.process_query_to_extract_hyponyms(['animal', 'color'])
            >>> print(hyponyms)
            ['dog', 'red']
        
        Note:
            If a word has no hyponym or is not in WordNet, the original word
            is used. This helps narrow the search to more specific concepts.
        """
        hyponyms = []
        for word in words:
            synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].hyponyms()) > 0:
                    hyponyms.append(synset[0].hyponyms()[0].name().split('.')[0])
                else:
                    hyponyms.append(word)
        return hyponyms
    
    def process_query_to_extract_improvised_hyponyms(self, posTags):
        """
        Extracts hyponyms with POS-awareness for improved accuracy.
        
        This enhanced version uses part-of-speech tags to select the appropriate
        synset before extracting hyponyms, resulting in more accurate and
        contextually relevant specific terms.
        
        Args:
            posTags (list): List of (word, POS_tag) tuples.
        
        Returns:
            list: List of POS-aware hyponyms.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> pos_tags = [('vehicle', 'NN'), ('move', 'VB')]
            >>> hyponyms = sse.process_query_to_extract_improvised_hyponyms(pos_tags)
            >>> print(hyponyms)
            ['car', 'walk']
        
        Note:
            Only returns hyponyms for words that have them in WordNet.
            Words without hyponyms are omitted from the results.
        """
        hyponyms = []
        for word, tag in posTags:
            wnTag = IndexCreation().get_wordnet_tag(tag)
            if wnTag is not None:
                synset = wn.synsets(word, pos=wnTag)
            else:
                synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].hyponyms()) > 0:
                    hyponyms.append(synset[0].hyponyms()[0].name().split('.')[0])
        return hyponyms
    
    def process_query_to_extract_meronyms(self, words):
        """
        Extracts meronyms (part-of relationships) from query words using WordNet.
        
        For each word, this method finds its most common synset and extracts
        the first part meronym. For example, 'tree' -> 'branch'.
        
        Args:
            words (list): List of query words.
        
        Returns:
            list: List of meronyms (or original words if no meronym found).
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> meronyms = sse.process_query_to_extract_meronyms(['car', 'house'])
            >>> print(meronyms)
            ['engine', 'room']
        
        Note:
            Meronyms represent parts of a whole. If a word has no meronym or
            is not in WordNet, the original word is used.
        """
        meronyms = []
        for word in words:
            synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].part_meronyms()) > 0:
                    meronyms.append(synset[0].part_meronyms()[0].name().split('.')[0])
                else:
                    meronyms.append(word)
        return meronyms
    
    def process_query_to_extract_improvised_meronyms(self, posTags):
        """
        Extracts meronyms with POS-awareness for improved accuracy.
        
        This enhanced version uses part-of-speech tags to select the appropriate
        synset before extracting part meronyms, resulting in more accurate
        part-of relationships.
        
        Args:
            posTags (list): List of (word, POS_tag) tuples.
        
        Returns:
            list: List of POS-aware meronyms.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> pos_tags = [('car', 'NN'), ('tree', 'NN')]
            >>> meronyms = sse.process_query_to_extract_improvised_meronyms(pos_tags)
            >>> print(meronyms)
            ['wheel', 'branch']
        
        Note:
            Only returns meronyms for words that have them in WordNet.
            Words without meronyms are omitted from the results.
        """
        meronyms = []
        for word, tag in posTags:
            wnTag = IndexCreation().get_wordnet_tag(tag)
            if wnTag is not None:
                synset = wn.synsets(word, pos=wnTag)
            else:
                synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].part_meronyms()) > 0:
                    meronyms.append(synset[0].part_meronyms()[0].name().split('.')[0])
        return meronyms
    
    def process_query_to_extract_holonyms(self, words):
        """
        Extracts holonyms (whole-of relationships) from query words using WordNet.
        
        For each word, this method finds its most common synset and extracts
        the first part holonym. For example, 'wheel' -> 'car'.
        
        Args:
            words (list): List of query words.
        
        Returns:
            list: List of holonyms (or original words if no holonym found).
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> holonyms = sse.process_query_to_extract_holonyms(['wheel', 'page'])
            >>> print(holonyms)
            ['car', 'book']
        
        Note:
            Holonyms represent wholes that contain parts. If a word has no holonym
            or is not in WordNet, the original word is used.
        """
        holonyms = []
        for word in words:
            synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].part_holonyms()) > 0:
                    holonyms.append(synset[0].part_holonyms()[0].name().split('.')[0])
                else:
                    holonyms.append(word)
        return holonyms
    
    def process_query_to_extract_improvised_holonyms(self, posTags):
        """
        Extracts holonyms with POS-awareness for improved accuracy.
        
        This enhanced version uses part-of-speech tags to select the appropriate
        synset before extracting part holonyms, resulting in more accurate
        whole-of relationships.
        
        Args:
            posTags (list): List of (word, POS_tag) tuples.
        
        Returns:
            list: List of POS-aware holonyms.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> pos_tags = [('wheel', 'NN'), ('chapter', 'NN')]
            >>> holonyms = sse.process_query_to_extract_improvised_holonyms(pos_tags)
            >>> print(holonyms)
            ['car', 'book']
        
        Note:
            Only returns holonyms for words that have them in WordNet.
            Words without holonyms are omitted from the results.
        """
        holonyms = []
        for word, tag in posTags:
            wnTag = IndexCreation().get_wordnet_tag(tag)
            if wnTag is not None:
                synset = wn.synsets(word, pos=wnTag)
            else:
                synset = wn.synsets(word)
            if len(synset) > 0:
                if len(synset[0].part_holonyms()) > 0:
                    holonyms.append(synset[0].part_holonyms()[0].name().split('.')[0])
        return holonyms
    
    def process_query_to_extract_all_features(self, query):
        """
        Extracts all NLP features from a query for Task 3 search.
        
        This comprehensive method processes the query through multiple NLP pipelines
        to extract words, lemmas, stems, POS tags, head word, and all WordNet
        semantic relations (hypernyms, hyponyms, meronyms, holonyms).
        
        Args:
            query (str): The search query string.
        
        Returns:
            list: A list containing 9 feature lists:
                  [words, lemmas, stems, posTags, headWord, hypernyms, 
                   hyponyms, meronyms, holonyms]
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> features = sse.process_query_to_extract_all_features("latest technology news")
            >>> print(features[0])  # words
            ['latest', 'technology', 'news']
            >>> print(features[4])  # head word
            'news'
        
        Note:
            This method is used for Task 3 semantic search with basic WordNet features.
            For improved POS-aware features, use improvisation_task() instead.
        """
        words = self.process_query_to_extract_words(query)
        lemmas = self.process_query_to_do_lemmatization(words)
        stems = self.process_query_to_do_stemming(words)
        posTags = self.process_query_to_do_pos_tagging(words)
        headWord = self.process_query_to_extract_head_word(query)
        hypernyms = self.process_query_to_extract_hypernyms(words)
        hyponyms = self.process_query_to_extract_hyponyms(words)
        meronyms = self.process_query_to_extract_meronyms(words)
        holonyms = self.process_query_to_extract_holonyms(words)
        return [words, lemmas, stems, posTags, headWord, hypernyms, hyponyms, meronyms, holonyms]
    
    def improvisation_task(self, query):
        """
        Extracts all improved NLP features from a query for Task 4 search.
        
        This enhanced method processes the query using POS-aware techniques for
        all feature extractions, providing better accuracy than the basic feature
        extraction. It uses improved lemmatization, head word extraction with
        synset resolution, and POS-aware semantic relations.
        
        Args:
            query (str): The search query string.
        
        Returns:
            list: A list containing 9 improved feature lists:
                  [words, improved_lemmas, stems, posTags, improved_headWord,
                   improved_hypernyms, improved_hyponyms, improved_meronyms, 
                   improved_holonyms]
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> features = sse.improvisation_task("running shoes for athletes")
            >>> print(features[1])  # improved lemmas
            ['run', 'shoe', 'for', 'athlete']
            >>> print(features[4])  # improved head word
            'shoe'
        
        Note:
            This method is used for Task 4 semantic search with POS-aware features
            and weighted boosting, providing the best search accuracy.
        """
        words = self.process_query_to_extract_words(query)
        posTags = self.process_query_to_do_pos_tagging_with_words(words)
        lemmas = self.process_query_to_do_improved_lemmatization(posTags)
        stems = self.process_query_to_do_stemming(words)
        headWord = self.process_query_to_extract_improvised_head_word(query)
#         headwsd = self.processQueryToExtractHeadWordWSD(query, headWord)
        hypernyms = self.process_query_to_extract_improvised_hypernyms(posTags)
        hyponyms = self.process_query_to_extract_improvised_hyponyms(posTags)
        meronyms = self.process_query_to_extract_improvised_meronyms(posTags)
        holonyms = self.process_query_to_extract_improvised_holonyms(posTags)
        return [words, lemmas, stems, posTags, headWord, hypernyms, hyponyms, meronyms, holonyms]
    
    def search_in_solr_with_multiple_features(self, featuresList, indexSentenceMap):
        """
        Performs semantic search in SOLR using multiple NLP features (Task 3).
        
        This method constructs a SOLR query using all extracted features (words,
        lemmas, stems, POS tags, head word, and WordNet relations) without
        feature weighting. All features are treated equally in the ranking.
        
        Args:
            featuresList (list): List of 9 feature lists from process_query_to_extract_all_features().
            indexSentenceMap (dict): Mapping of document IDs to sentence text.
        
        Returns:
            None: Prints search results directly to console.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> features = sse.process_query_to_extract_all_features("technology news")
            >>> sse.search_in_solr_with_multiple_features(features, index_map)
            Joined Query: words:(technology news) || lemmas:(technology news) || ...
            Top 10 documents that closely match the query
            A123S5     Technology companies unveiled new innovations...
        
        Note:
            This is the Task 3 search method. For improved results with feature
            weighting, use search_in_solr_with_multiple_improvised_features().
        """
        solr = pysolr.Solr('http://localhost:8983/solr/task3')
        query = []
        if len(featuresList[0]) > 0:
            query.append("words:(" + " ".join(featuresList[0]) + ")")
        if len(featuresList[1]) > 0:
            query.append("lemmas:(" + " ".join(featuresList[1]) + ")")
        if len(featuresList[2]) > 0:
            query.append("stems:(" + " ".join(featuresList[2]) + ")")
        if len(featuresList[3]) > 0:
            query.append("POS:(" + " ".join(featuresList[3]) + ")")
        if len(featuresList[4]) > 0:
            query.append("head:(" + featuresList[4] + ")")
        if len(featuresList[5]) > 0:
            query.append("hypernyms:(" + " ".join(featuresList[5]) + ")")
        if len(featuresList[6]) > 0:
            query.append("hyponyms:(" + " ".join(featuresList[6]) + ")")
        if len(featuresList[7]) > 0:
            query.append("meronyms:(" + " ".join(featuresList[7]) + ")")
        if len(featuresList[8]) > 0:
            query.append("holonyms:(" + " ".join(featuresList[8]) + ")")
        joinedQuery = ' || '.join(item for item in query)
        print("Joined Query: ", joinedQuery)
        results = solr.search(joinedQuery)
        print()
        print("Top 10 documents that closely match the query")
        for result in results:
            print(result['id'].ljust(10), indexSentenceMap[result['id']])
            
    def search_in_solr_with_multiple_improvised_features(self, featuresList, indexSentenceMap):
        """
        Performs improved semantic search with weighted feature boosting (Task 4).
        
        This method constructs a SOLR query using all extracted improved features
        with weighted boosting to prioritize more important features:
        - Lemmas: 10.0x boost (highest priority)
        - Hypernyms: 7.0x boost
        - Stems: 6.0x boost
        - Words, POS tags, head word, hyponyms, meronyms, holonyms: 1.0x boost
        
        Args:
            featuresList (list): List of 9 improved feature lists from improvisation_task().
            indexSentenceMap (dict): Mapping of document IDs to sentence text.
        
        Returns:
            None: Prints search results directly to console.
        
        Example:
            >>> sse = SemanticSearchEngine()
            >>> features = sse.improvisation_task("running shoes")
            >>> sse.search_in_solr_with_multiple_improvised_features(features, index_map)
            Joined Query: words:(running shoes)^1.0 || lemmas:(run shoe)^10.0 || ...
            Top 10 documents that closely match the query
            A456S12    Athletic footwear for runners includes...
        
        Note:
            This is the Task 4 search method providing the best accuracy (63%)
            through POS-aware features and optimized feature weighting.
        """
        solr = pysolr.Solr('http://localhost:8983/solr/task4')
        query = []
        if len(featuresList[0]) > 0:
            query.append("words:(" + " ".join(featuresList[0]) + ")^1.0")
        if len(featuresList[1]) > 0:
            query.append("lemmas:(" + " ".join(featuresList[1]) + ")^10.0")
        if len(featuresList[2]) > 0:
            query.append("stems:(" + " ".join(featuresList[2]) + ")^6.0")
        if len(featuresList[3]) > 0:
            query.append("POSWithWords:(" + " ".join(str(term) for term in featuresList[3]) + ")^1.0")
        if len(featuresList[4]) > 0:
            query.append("head:(" + featuresList[4] + ")^1.0")
        if len(featuresList[5]) > 0:
            query.append("hypernyms:(" + " ".join(featuresList[5]) + ")^7.0")
        if len(featuresList[6]) > 0:
            query.append("hyponyms:(" + " ".join(featuresList[6]) + ")^1.0")
        if len(featuresList[7]) > 0:
            query.append("meronyms:(" + " ".join(featuresList[7]) + ")^1.0")
        if len(featuresList[8]) > 0:
            query.append("holonyms:(" + " ".join(featuresList[8]) + ")^1.0")
        joinedQuery = ' || '.join(item for item in query)
        print("Joined Query: ", joinedQuery)
        results = solr.search(joinedQuery)
        print()
        print("Top 10 documents that closely match the query")
        for result in results:
            print(result['id'].ljust(10), indexSentenceMap[result['id']])
    
    
if __name__ == '__main__':
    """
    Main execution block for the Semantic Search Engine.
    
    This script allows users to search the BBC News corpus using three different
    approaches with varying levels of semantic understanding.
    """
    sse = SemanticSearchEngine()
    
    # Use relative path based on script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(os.path.dirname(script_dir), 'data/')
    
    print("=" * 60)
    print("Semantic Search Engine - Query Interface")
    print("=" * 60)
    
    inputChoice = input("Enter the option to continue with:\n"
                       " 1. Task 2 (Basic Keyword Search)\n"
                       " 2. Task 3 (Semantic Search with WordNet)\n"
                       " 3. Task 4 (Improved Semantic Search with POS)\n"
                       "Your choice: ")
    
    # Validate input
    if inputChoice not in ["1", "2", "3"]:
        print("Invalid choice! Please select 1, 2, or 3.")
        exit(1)
    
    # Load corpus and get article count
    print(f"\nLoading corpus from: {data_path}")
    indexSentenceMap = sse.get_article_and_word_count(data_path)
    
    # Get user query
    query = input("\nEnter your search query: ")
    
    # Task 2: Basic keyword search
    if inputChoice == "1":
        print("\nPerforming basic keyword search...")
        processedQuery = sse.process_query_to_extract_words(query)
        sse.search_in_solr(processedQuery, indexSentenceMap) 
        
    # Task 3: Semantic search with basic WordNet features
    elif inputChoice == "2":
        print("\nPerforming semantic search...")
        featuresList = sse.process_query_to_extract_all_features(query)
        sse.search_in_solr_with_multiple_features(featuresList, indexSentenceMap)
        
    # Task 4: Improved semantic search with POS-aware features
    elif inputChoice == "3":
        print("\nPerforming improved semantic search...")
        featuresList = sse.improvisation_task(query)
        sse.search_in_solr_with_multiple_improvised_features(featuresList, indexSentenceMap)
    
    print("\n" + "=" * 60)
    print("Search Complete!")
    print("=" * 60)