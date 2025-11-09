"""
IndexCreation Module for Semantic Search Engine

This module handles the creation of search indices for the BBC News corpus.
It processes articles through various NLP pipelines to extract features for
keyword-based and semantic search capabilities.

Features extracted include:
- Tokenization and word extraction
- Lemmatization (basic and POS-aware)
- Stemming
- Part-of-Speech (POS) tagging
- Head word extraction using dependency parsing
- Semantic relations (hypernyms, hyponyms, meronyms, holonyms)

Authors: Deepak Shanmugam, Mohanakrishna V H, Vidya Sri Mani
"""

from _functools import reduce
import collections
import csv
import io
import json
import os

from nltk import pos_tag
from nltk import tokenize
from nltk.corpus import wordnet as wn
from nltk.parse.corenlp import CoreNLPDependencyParser
from nltk.stem import WordNetLemmatizer
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
import pysolr

import pandas as pd


class IndexCreation():
    """
    Main class for creating and managing search indices.
    
    This class provides methods to preprocess the corpus, extract various
    NLP features, and index them using Apache SOLR for efficient retrieval.
    """

    def preprocess_corpus(self, path):
        """
        Preprocess the entire corpus and create basic word indices.
        
        This method reads all articles, removes titles, tokenizes content,
        and creates index mappings for both words and sentences.
        
        Args:
            path (str): Directory path containing the corpus text files
            
        Returns:
            tuple: Contains the following elements:
                - data (list): Processed article data as list of sentence lists
                - indexWordsMap (OrderedDict): Maps document IDs to word lists
                - indexSentenceMap (OrderedDict): Maps document IDs to original sentences
                - wordsDFrame (DataFrame): Pandas DataFrame of word mappings
                - jsonFileName (str): Name of the generated JSON file (Task2.json)
        """
        print("Pre-processing and Tokenizing...")
        # Read all articles from the specified directory
        data = self.read_articles(path)
        # Remove article titles to focus on content
        data = self.remove_article_title(data)

        # Create index mappings for efficient retrieval
        indexWordsMap, indexSentenceMap = self.create_index_map(data)
        
        # Export to CSV for backup/analysis
        with io.open('MainData.csv', 'w', encoding='utf-8', errors='ignore') as f:
            w = csv.writer(f)
            w.writerows(indexWordsMap.items())
        
        # Create DataFrame for easier manipulation
        wordsDFrame = pd.DataFrame(list(indexWordsMap.items()), columns=['id', 'words'])

        # Export to JSON for SOLR indexing (Task 2 - Keyword Search)
        jsonFileName = 'Task2.json'
        wordsDFrame.to_json(jsonFileName, orient='records')
        return data, indexWordsMap, indexSentenceMap, wordsDFrame, jsonFileName

    def read_articles(self, path):
        """
        Read all text files from the corpus directory.
        
        Articles are read in numerical order and stored as a list.
        
        Args:
            path (str): Directory path containing article text files
            
        Returns:
            list: List of article contents as strings
        """
        data = []
        # Sort files numerically (1.txt, 2.txt, ... 2225.txt)
        for f in sorted(os.listdir(path), key=lambda x: int(x.split('.')[0])):
            with io.open(path + f, 'r', encoding='utf-8', errors='ignore') as dataFile:
                data.append(dataFile.read())
        return data

    def remove_article_title(self, data):
        """
        Remove article titles from the corpus data.
        
        BBC News articles typically have a title separated by double newlines.
        This method removes titles to prevent them from skewing search results.
        
        Args:
            data (list): List of article contents as strings
            
        Returns:
            list: List of articles split into sentences, without titles
        """
        for i in range(len(data)):
            # Tokenize into sentences
            sentences = tokenize.sent_tokenize(data.pop(i).strip())
            # Split first sentence to check for title
            temp = sentences.pop(0).split('\n\n')
            # If title exists, keep only the content after it
            if len(temp) == 2:
                sentences.insert(0, temp[1])
            data.insert(i, sentences)
        return data

    def create_index_map(self, data):
        """
        Create index mappings for sentences and their tokenized words.
        
        Each sentence is assigned a unique ID in the format: A<article_num>S<sentence_num>
        Example: A1S1 = Article 1, Sentence 1
        
        Args:
            data (list): List of articles, where each article is a list of sentences
            
        Returns:
            tuple: (indexWordsMap, indexSentenceMap)
                - indexWordsMap (OrderedDict): Maps IDs to unique word lists
                - indexSentenceMap (OrderedDict): Maps IDs to original sentences
        """
        indexWordsMap = collections.OrderedDict()
        indexSentenceMap = collections.OrderedDict()
        
        for i in range(0, len(data)):
            for j in range(0, len(data[i])):
                # Create unique identifier for each sentence
                index = 'A' + str(i + 1) + 'S' + str(j + 1)
                # Store original sentence
                indexSentenceMap[index] = data[i][j]
                # Store unique words (set removes duplicates)
                indexWordsMap[index] = list(set(word_tokenize(data[i][j])))
        return indexWordsMap, indexSentenceMap

    def extract_features(self, indexWordsMap, indexSentenceMap):
        """
        Extract semantic NLP features for Task 3 (Semantic Search).
        
        This method extracts multiple linguistic features including:
        - Lemmatization (word base forms)
        - Stemming (word stems)
        - POS tags (part-of-speech)
        - Head words (main concept via dependency parsing)
        - Semantic relations (hypernyms, hyponyms, meronyms, holonyms)
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            indexSentenceMap (OrderedDict): Maps document IDs to sentences
            
        Returns:
            str: Filename of the generated JSON file (Task3.json)
        """
        # Create DataFrames for each feature type
        wordsDFrame = pd.DataFrame(list(indexWordsMap.items()), columns=['id', 'words'])
        
        # Extract basic lemmas
        indexLemmaMap = self.lemmatize_words(indexWordsMap)
        lemmaDFrame = pd.DataFrame(list(indexLemmaMap.items()), columns=['id', 'lemmas'])
        
        # Extract word stems
        indexStemMap = self.stem_words(indexWordsMap)
        stemDFrame = pd.DataFrame(list(indexStemMap.items()), columns=['id', 'stems'])
        
        # Extract POS tags
        indexPOSMap = self.tag_pos_words(indexWordsMap)
        POSDFrame = pd.DataFrame(list(indexPOSMap.items()), columns=['id', 'POS'])
        
        # Extract head words (main concepts)
        indexHeadMap = self.find_head_word(indexSentenceMap)
        HeadDFrame = pd.DataFrame(list(indexHeadMap.items()), columns=['id', 'head'])
        
        # Extract semantic relations using WordNet
        indexHypernymMap = self.extract_hypernyms(indexWordsMap)
        HypernymDFrame = pd.DataFrame(list(indexHypernymMap.items()), columns=['id', 'hypernyms'])
        
        indexHyponymMap = self.extract_hyponyms(indexWordsMap)
        HyponymDFrame = pd.DataFrame(list(indexHyponymMap.items()), columns=['id', 'hyponyms'])
        
        indexMeronymMap = self.extract_meronyms(indexWordsMap)
        MeronymDFrame = pd.DataFrame(list(indexMeronymMap.items()), columns=['id', 'meronyms'])
        
        indexHolonymMap = self.extract_holonyms(indexWordsMap)
        HolonymDFrame = pd.DataFrame(list(indexHolonymMap.items()), columns=['id', 'holonyms'])
        
        # Merge all feature DataFrames on document ID
        dfList = [wordsDFrame, lemmaDFrame, stemDFrame, POSDFrame, HeadDFrame, 
                  HypernymDFrame, HyponymDFrame, MeronymDFrame, HolonymDFrame]
        finalDFrame = reduce(lambda left, right: pd.merge(left, right, on='id'), dfList)

        # Export to JSON for SOLR indexing (Task 3 - Semantic Search)
        jsonFileName = 'Task3.json'
        finalDFrame.to_json(jsonFileName, orient='records')
        return jsonFileName
    
    def extract_improvised_features(self, indexWordsMap, indexSentenceMap):
        """
        Extract enhanced semantic features for Task 4 (Improved Semantic Search).
        
        This is an optimized version of extractFeatures() that uses:
        - POS-aware lemmatization for better accuracy
        - Improved head word extraction with synset resolution
        - Context-aware semantic relation extraction
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            indexSentenceMap (OrderedDict): Maps document IDs to sentences
            
        Returns:
            str: Filename of the generated JSON file (Task4.json)
        """
        # Create DataFrames for each feature type
        wordsDFrame = pd.DataFrame(list(indexWordsMap.items()), columns=['id', 'words'])
        
        # POS tagging with words (needed for improved lemmatization)
        indexPOSWithWordsMap = self.tag_pos_with_words(indexWordsMap)
        POSDFrame = pd.DataFrame(list(indexPOSWithWordsMap.items()), columns=['id', 'POSWithWords'])
        
        # POS-aware lemmatization (more accurate than basic lemmatization)
        indexLemmaMap = self.improved_lemmatize_words(indexPOSWithWordsMap)
        lemmaDFrame = pd.DataFrame(list(indexLemmaMap.items()), columns=['id', 'lemmas'])
        
        # Stemming remains the same
        indexStemMap = self.stem_words(indexWordsMap)
        stemDFrame = pd.DataFrame(list(indexStemMap.items()), columns=['id', 'stems'])
        
        # Improved head word extraction with synset resolution
        indexHeadMap = self.find_improvised_head_word(indexSentenceMap)
        HeadDFrame = pd.DataFrame(list(indexHeadMap.items()), columns=['id', 'head'])
        
        # POS-aware semantic relation extraction
        indexHypernymMap = self.extract_improvised_hypernyms(indexWordsMap)
        HypernymDFrame = pd.DataFrame(list(indexHypernymMap.items()), columns=['id', 'hypernyms'])
        
        indexHyponymMap = self.extract_improvised_hyponyms(indexWordsMap)
        HyponymDFrame = pd.DataFrame(list(indexHyponymMap.items()), columns=['id', 'hyponyms'])
        
        indexMeronymMap = self.extract_improvised_meronyms(indexWordsMap)
        MeronymDFrame = pd.DataFrame(list(indexMeronymMap.items()), columns=['id', 'meronyms'])
        
        indexHolonymMap = self.extract_improvised_holonyms(indexWordsMap)
        HolonymDFrame = pd.DataFrame(list(indexHolonymMap.items()), columns=['id', 'holonyms'])
        
        # Merge all feature DataFrames
        dfList = [wordsDFrame, lemmaDFrame, stemDFrame, POSDFrame, HeadDFrame, 
                  HypernymDFrame, HyponymDFrame, MeronymDFrame, HolonymDFrame]
        finalDFrame = reduce(lambda left, right: pd.merge(left, right, on='id'), dfList)

        # Export to JSON for SOLR indexing (Task 4 - Improved Semantic Search)
        jsonFileName = 'Task4.json'
        finalDFrame.to_json(jsonFileName, orient='records')
        return jsonFileName

    def lemmatize_words(self, indexWordsMap):
        """
        Perform basic lemmatization on all words.
        
        Lemmatization reduces words to their dictionary base form (lemma).
        Example: "running" -> "run", "better" -> "good"
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to lemmatized word lists
        """
        print("Lemmatizing...")
        indexLemmaMap = collections.OrderedDict()
        wnl = WordNetLemmatizer()
        
        for k, v in indexWordsMap.items():
            # Lemmatize each word (defaults to noun if POS not specified)
            indexLemmaMap[k] = [wnl.lemmatize(word) for word in v]
        return indexLemmaMap
    
    def improved_lemmatize_words(self, indexPOSWithWordsMap):
        """
        Perform POS-aware lemmatization for improved accuracy.
        
        This method uses POS tags to lemmatize words correctly based on their
        grammatical role. This is more accurate than basic lemmatization.
        Example: "better" as adjective -> "good", as verb -> "better"
        
        Args:
            indexPOSWithWordsMap (OrderedDict): Maps IDs to (word, POS_tag) tuples
            
        Returns:
            OrderedDict: Maps document IDs to improved lemmatized word lists
        """
        print("Improvised Lemmatizing...")
        indexLemmaMap = collections.OrderedDict()
        wnl = WordNetLemmatizer()
        
        for k, v in indexPOSWithWordsMap.items():
            lemmasList = []
            for word, tag in v:
                # Convert NLTK POS tag to WordNet POS tag
                wnTag = self.get_wordnet_tag(tag)
                if wnTag is None:
                    # Default to noun if POS unknown
                    lemmasList.append(wnl.lemmatize(word))
                else:
                    # Use POS-specific lemmatization
                    lemmasList.append(wnl.lemmatize(word, pos=wnTag))
            indexLemmaMap[k] = lemmasList
        return indexLemmaMap
    
    def get_wordnet_tag(self, tag):
        """
        Convert NLTK POS tags to WordNet POS tags.
        
        NLTK uses Penn Treebank tags (JJ, VB, NN, etc.) while WordNet uses
        simpler tags (ADJ, VERB, NOUN, ADV). This method performs the conversion.
        
        Args:
            tag (str): NLTK POS tag (e.g., 'JJ', 'VBD', 'NN', 'RB')
            
        Returns:
            str or None: WordNet POS tag constant, or None if not mapped
        """
        if tag.startswith('J'):
            return wn.ADJ  # Adjective
        elif tag.startswith('V'):
            return wn.VERB  # Verb
        elif tag.startswith('N'):
            return wn.NOUN  # Noun
        elif tag.startswith('R'):
            return wn.ADV  # Adverb
        else:
            return None  # Other POS types

    def stem_words(self, indexWordsMap):
        """
        Perform stemming on all words using Porter Stemmer.
        
        Stemming reduces words to their root form by removing suffixes.
        This is faster but less accurate than lemmatization.
        Example: "running" -> "run", "easily" -> "easili"
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to stemmed word lists
        """
        print("Stemming...")
        indexStemMap = collections.OrderedDict()
        stemmer = PorterStemmer()
        
        for k, v in indexWordsMap.items():
            # Stem each word
            indexStemMap[k] = [stemmer.stem(word) for word in v]
        return indexStemMap

    def tag_pos_words(self, indexWordsMap):
        """
        Extract POS tags (without words) for all words.
        
        Part-of-Speech tagging identifies the grammatical role of each word
        (noun, verb, adjective, etc.). This version returns only the tags.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to POS tag lists
        """
        print("POS Tagging...")
        indexPOSMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            posTags = []
            # Get POS tag for each word
            for taggedWord in pos_tag(v):
                posTags.append(taggedWord[1])  # Extract only the tag
            indexPOSMap[k] = posTags
        return indexPOSMap
    
    def tag_pos_with_words(self, indexWordsMap):
        """
        Extract POS tags along with words as tuples.
        
        This version returns both words and their POS tags, which is needed
        for improved lemmatization and semantic relation extraction.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps IDs to lists of (word, POS_tag) tuples
        """
        print("Improvised POS Tagging...")
        indexPOSWithWordsMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            # Get (word, POS) tuples for each word
            indexPOSWithWordsMap[k] = pos_tag(v)
        return indexPOSWithWordsMap

    def find_head_word(self, indexSentenceMap):
        """
        Extract the head word (main concept) from each sentence using dependency parsing.
        
        Uses Stanford CoreNLP to parse sentence dependencies and identify the
        root word, which represents the main action or concept.
        
        Args:
            indexSentenceMap (OrderedDict): Maps document IDs to sentences
            
        Returns:
            OrderedDict: Maps document IDs to head words
            
        Note:
            Requires Stanford CoreNLP server running on localhost:9000
        """
        print("Head Word Extraction...")
        indexHeadMap = collections.OrderedDict()
        # Connect to CoreNLP server
        dependency_parser = CoreNLPDependencyParser('http://localhost:9000')
        
        for k, v in indexSentenceMap.items():
            # Parse sentence to get dependency tree
            parsedSentence = list(dependency_parser.raw_parse(v))[0]
            # Get the ROOT node value (head word)
            rootValue = list(list(parsedSentence.nodes.values())[0]['deps']['ROOT'])[0]
            # Find the word corresponding to the root node
            for n in parsedSentence.nodes.values():
                if n['address'] == rootValue:
                    indexHeadMap[k] = n['word']
                    break
        return indexHeadMap
    
    def find_improvised_head_word(self, indexSentenceMap):
        """
        Extract improved head words with synset resolution.
        
        This enhanced version not only finds the head word but also resolves
        it to its WordNet synset base form for better semantic matching.
        
        Args:
            indexSentenceMap (OrderedDict): Maps document IDs to sentences
            
        Returns:
            OrderedDict: Maps document IDs to resolved head words
            
        Note:
            Requires Stanford CoreNLP server running on localhost:9000
        """
        print("Improvised Head Word Extraction...")
        indexHeadMap = collections.OrderedDict()
        dependency_parser = CoreNLPDependencyParser('http://localhost:9000')
        
        for k, v in indexSentenceMap.items():
            # Parse sentence to get dependency tree
            parsedSentence = list(dependency_parser.raw_parse(v))[0]
            rootValue = list(list(parsedSentence.nodes.values())[0]['deps']['ROOT'])[0]
            
            for n in parsedSentence.nodes.values():
                if n['address'] == rootValue:
                    headWord = n['word']
                    # Resolve head word to synset base form
                    if len(headWord) > 0:
                        _, tag = pos_tag([headWord])[0]
                        wnTag = IndexCreation().get_wordnet_tag(tag)
                        if wnTag is not None:
                            synset = wn.synsets(headWord, pos=wnTag)
                            if len(synset) > 0:
                                # Use synset base form instead of original word
                                headWord = synset[0].name().split('.')[0]
                    indexHeadMap[k] = headWord
                    break
        return indexHeadMap

    def extract_hypernyms(self, indexWordsMap):
        """
        Extract hypernyms (more general terms) for all words.
        
        Hypernyms represent broader concepts. For example:
        - "dog" -> "animal"
        - "car" -> "vehicle"
        
        Uses WordNet to find the first hypernym for each word.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to hypernym lists
        """
        print("Hypernyms Extraction...")
        indexHypernymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            hypernymList = []
            for word in v:
                synset = wn.synsets(word)
                if len(synset) > 0:
                    if len(synset[0].hypernyms()) > 0:
                        # Get first hypernym
                        hypernymList.append(synset[0].hypernyms()[0].name().split('.')[0])
                else:
                    # If no synset found, keep original word
                    hypernymList.append(word)
            indexHypernymMap[k] = hypernymList
        return indexHypernymMap
    
    def extract_improvised_hypernyms(self, indexWordsMap):
        """
        Extract hypernyms with POS-aware synset lookup.
        
        This improved version uses POS tags to find more accurate hypernyms
        by constraining WordNet lookup to the correct part of speech.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to improved hypernym lists
        """
        print("Improvised Hypernyms Extraction...")
        indexHypernymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            hypernymList = []
            for word in v:
                # Get POS tag for the word
                _, tag = pos_tag([word])[0]
                wnTag = IndexCreation().get_wordnet_tag(tag)
                
                # Look up synset with POS constraint if available
                if wnTag is not None:
                    synset = wn.synsets(word, pos=wnTag)
                else:
                    synset = wn.synsets(word)
                
                if len(synset) > 0:
                    if len(synset[0].hypernyms()) > 0:
                        hypernymList.append(synset[0].hypernyms()[0].name().split('.')[0])
            indexHypernymMap[k] = hypernymList
        return indexHypernymMap

    def extract_hyponyms(self, indexWordsMap):
        """
        Extract hyponyms (more specific terms) for all words.
        
        Hyponyms represent narrower concepts. For example:
        - "animal" -> "dog"
        - "vehicle" -> "car"
        
        Uses WordNet to find the first hyponym for each word.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to hyponym lists
        """
        print("Hyponyms Extraction...")
        indexHyponymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            hyponymList = []
            for word in v:
                synset = wn.synsets(word)
                if len(synset) > 0:
                    if len(synset[0].hyponyms()) > 0:
                        # Get first hyponym
                        hyponymList.append(synset[0].hyponyms()[0].name().split('.')[0])
                else:
                    # If no synset found, keep original word
                    hyponymList.append(word)
            indexHyponymMap[k] = hyponymList
        return indexHyponymMap
    
    def extract_improvised_hyponyms(self, indexWordsMap):
        """
        Extract hyponyms with POS-aware synset lookup.
        
        This improved version uses POS tags to find more accurate hyponyms
        by constraining WordNet lookup to the correct part of speech.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to improved hyponym lists
        """
        print("Improvised Hyponyms Extraction...")
        indexHyponymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            hyponymList = []
            for word in v:
                # Get POS tag for the word
                _, tag = pos_tag([word])[0]
                wnTag = IndexCreation().get_wordnet_tag(tag)
                
                # Look up synset with POS constraint if available
                if wnTag is not None:
                    synset = wn.synsets(word, pos=wnTag)
                else:
                    synset = wn.synsets(word)
                
                if len(synset) > 0:
                    if len(synset[0].hyponyms()) > 0:
                        hyponymList.append(synset[0].hyponyms()[0].name().split('.')[0])
            indexHyponymMap[k] = hyponymList
        return indexHyponymMap

    def extract_meronyms(self, indexWordsMap):
        """
        Extract meronyms (part-whole relationships) for all words.
        
        Meronyms represent parts of a whole. For example:
        - "car" -> "wheel", "engine"
        - "tree" -> "branch", "leaf"
        
        Uses WordNet to find the first part meronym for each word.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to meronym lists
        """
        print("Meronyms Extraction...")
        indexMeronymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            meronymList = []
            for word in v:
                synset = wn.synsets(word)
                if len(synset) > 0:
                    if len(synset[0].part_meronyms()) > 0:
                        # Get first part meronym
                        meronymList.append(synset[0].part_meronyms()[0].name().split('.')[0])
                else:
                    # If no synset found, keep original word
                    meronymList.append(word)
            indexMeronymMap[k] = meronymList
        return indexMeronymMap
    
    def extract_improvised_meronyms(self, indexWordsMap):
        """
        Extract meronyms with POS-aware synset lookup.
        
        This improved version uses POS tags to find more accurate meronyms
        by constraining WordNet lookup to the correct part of speech.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to improved meronym lists
        """
        print("Improvised Meronyms Extraction...")
        indexMeronymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            meronymList = []
            for word in v:
                # Get POS tag for the word
                _, tag = pos_tag([word])[0]
                wnTag = IndexCreation().get_wordnet_tag(tag)
                
                # Look up synset with POS constraint if available
                if wnTag is not None:
                    synset = wn.synsets(word, pos=wnTag)
                else:
                    synset = wn.synsets(word)
                
                if len(synset) > 0:
                    if len(synset[0].part_meronyms()) > 0:
                        meronymList.append(synset[0].part_meronyms()[0].name().split('.')[0])
            indexMeronymMap[k] = meronymList
        return indexMeronymMap

    def extract_holonyms(self, indexWordsMap):
        """
        Extract holonyms (whole-part relationships) for all words.
        
        Holonyms represent the whole that contains the part. For example:
        - "wheel" -> "car"
        - "branch" -> "tree"
        
        Uses WordNet to find the first part holonym for each word.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to holonym lists
        """
        print("Holonyms Extraction...")
        indexHolonymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            holonymList = []
            for word in v:
                synset = wn.synsets(word)
                if len(synset) > 0:
                    if len(synset[0].part_holonyms()) > 0:
                        # Get first part holonym
                        holonymList.append(synset[0].part_holonyms()[0].name().split('.')[0])
                else:
                    # If no synset found, keep original word
                    holonymList.append(word)
            indexHolonymMap[k] = holonymList
        return indexHolonymMap
    
    def extract_improvised_holonyms(self, indexWordsMap):
        """
        Extract holonyms with POS-aware synset lookup.
        
        This improved version uses POS tags to find more accurate holonyms
        by constraining WordNet lookup to the correct part of speech.
        
        Args:
            indexWordsMap (OrderedDict): Maps document IDs to word lists
            
        Returns:
            OrderedDict: Maps document IDs to improved holonym lists
        """
        print("Improvised Holonyms Extraction...")
        indexHolonymMap = collections.OrderedDict()
        
        for k, v in indexWordsMap.items():
            holonymList = []
            for word in v:
                # Get POS tag for the word
                _, tag = pos_tag([word])[0]
                wnTag = IndexCreation().get_wordnet_tag(tag)
                
                # Look up synset with POS constraint if available
                if wnTag is not None:
                    synset = wn.synsets(word, pos=wnTag)
                else:
                    synset = wn.synsets(word)
                
                if len(synset) > 0:
                    if len(synset[0].part_holonyms()) > 0:
                        holonymList.append(synset[0].part_holonyms()[0].name().split('.')[0])
            indexHolonymMap[k] = holonymList
        return indexHolonymMap

    def index_features_with_solr(self, jsonFileName, inputChoice):
        """
        Index the extracted features into Apache SOLR.
        
        This method deletes any existing documents in the SOLR core and
        adds new documents from the generated JSON file containing all
        extracted features.
        
        Args:
            jsonFileName (str): Name of the JSON file with extracted features
            inputChoice (str): Task number ("1", "2", or "3") determining the SOLR core
                             - "1" uses task2 core (keyword search)
                             - "2" uses task3 core (semantic search)
                             - "3" uses task4 core (improved semantic search)
        
        Note:
            Requires Apache SOLR running on localhost:8983 with cores:
            - task2, task3, and task4
        """
        print("Indexing...")
        # Connect to appropriate SOLR core based on task choice
        solr = pysolr.Solr('http://localhost:8983/solr/task' + str(int(inputChoice) + 1))
        
        # Clear existing documents from the core
        solr.delete(q='*:*')
        
        # Load extracted features from JSON file
        # Use relative path based on script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.join(script_dir, jsonFileName)
        
        with open(json_path, 'rb') as jsonFile:
            entry = json.load(jsonFile)
        
        # Add documents to SOLR
        solr.add(entry)
        print(f"Successfully indexed {len(entry)} documents to SOLR core task{int(inputChoice) + 1}")


if __name__ == '__main__':
    """
    Main execution block for the Semantic Search Engine indexing process.
    
    This script provides three options for indexing the BBC News corpus:
    
    Task 1 (Option 1): Basic keyword search with lemmatization and stemming
    Task 2 (Option 2): Semantic search with hypernyms, hyponyms, meronyms, holonyms
    Task 3 (Option 3): Improved semantic search with POS-aware feature extraction
    
    Usage:
        1. Ensure Stanford CoreNLP server is running on localhost:9000 for Tasks 2 and 3
        2. Ensure Apache SOLR is running on localhost:8983 with cores task2, task3, task4
        3. Run the script and select the desired task option
        4. The script will process the corpus and index features to SOLR
    """
    ic = IndexCreation()
    
    # Use relative path based on script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # data folder is at the same level as pkg folder
    data_path = os.path.join(os.path.dirname(script_dir), 'data/')
    
    # Present task options to user
    print("=" * 60)
    print("Semantic Search Engine - Index Creation")
    print("=" * 60)
    inputChoice = input("Enter the option to continue with:\n"
                       " 1. Task 2 (Keyword Search with Lemmatization/Stemming)\n"
                       " 2. Task 3 (Semantic Search with WordNet Relations)\n"
                       " 3. Task 4 (Improved Semantic Search with POS Tags)\n"
                       "Your choice: ")
    
    # Validate input
    if inputChoice not in ["1", "2", "3"]:
        print("Invalid choice! Please select 1, 2, or 3.")
        exit(1)
    
    # Preprocess the corpus (common to all tasks)
    print(f"\nProcessing corpus from: {data_path}")
    data, indexWordsMap, indexSentenceMap, wordsDFrame, jsonFileName = ic.preprocess_corpus(data_path)
    
    # Execute the selected task
    if inputChoice == "1":
        # Task 2: Basic keyword search (only uses preprocessed data)
        print("\nTask 2: Indexing with basic features...")
        ic.index_features_with_solr(jsonFileName, inputChoice)
        
    elif inputChoice == "2":
        # Task 3: Semantic search with basic WordNet features
        print("\nTask 3: Extracting semantic features...")
        jsonFileName = ic.extract_features(indexWordsMap, indexSentenceMap)
        ic.index_features_with_solr(jsonFileName, inputChoice)
        
    elif inputChoice == "3":
        # Task 4: Improved semantic search with POS-aware features
        print("\nTask 4: Extracting improved semantic features...")
        jsonFileName = ic.extract_improvised_features(indexWordsMap, indexSentenceMap)
        ic.index_features_with_solr(jsonFileName, inputChoice)
    
    print("\n" + "=" * 60)
    print("Indexing Complete!")
    print("=" * 60)