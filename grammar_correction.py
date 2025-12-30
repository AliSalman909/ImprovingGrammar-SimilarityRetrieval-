"""
ASSIGNMENT 3: GRAMMAR CORRECTION AND REFINEMENT
Improves grammatical accuracy and readability of abstractive summaries

Features:
1. Automatic Grammar Correction
2. POS-Based Refinement
3. Subject-Verb Agreement
4. Tense Consistency
5. Article Correction
6. Redundancy Removal
"""

import re
import numpy as np
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional


# ============================================================================
# PART-OF-SPEECH (POS) TAGGER - Rule-Based Implementation
# ============================================================================

class POSTagger:
    """
    Rule-based POS tagger for English
    Assigns grammatical tags to words
    """
    
    def __init__(self):
        # Common word lists for POS tagging
        self.determiners = {'the', 'a', 'an', 'this', 'that', 'these', 'those', 
                           'my', 'your', 'his', 'her', 'its', 'our', 'their'}
        
        self.pronouns = {'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 
                        'him', 'her', 'us', 'them', 'who', 'whom', 'which', 'what'}
        
        self.prepositions = {'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
                            'from', 'about', 'against', 'between', 'into', 'through',
                            'during', 'before', 'after', 'above', 'below', 'under'}
        
        self.conjunctions = {'and', 'or', 'but', 'nor', 'yet', 'so', 'for',
                            'because', 'although', 'while', 'if', 'unless', 'until'}
        
        self.modals = {'can', 'could', 'may', 'might', 'must', 'shall', 'should',
                      'will', 'would'}
        
        self.be_verbs = {'be', 'am', 'is', 'are', 'was', 'were', 'been', 'being'}
        
        self.have_verbs = {'have', 'has', 'had', 'having'}
        
        # Common verb endings
        self.verb_endings = {'ed', 'ing', 'en', 's', 'es'}
        
        # Common noun endings
        self.noun_endings = {'tion', 'sion', 'ment', 'ness', 'ity', 'er', 'or', 'ism'}
        
        # Common adjective endings
        self.adj_endings = {'ful', 'less', 'ous', 'ive', 'al', 'able', 'ible'}
    
    def tag_word(self, word: str, prev_tag: str = None) -> str:
        """
        Assign POS tag to a single word
        
        Tags:
        - DET: Determiner
        - PRON: Pronoun
        - NOUN: Noun
        - VERB: Verb
        - ADJ: Adjective
        - ADV: Adverb
        - PREP: Preposition
        - CONJ: Conjunction
        - NUM: Number
        """
        word_lower = word.lower()
        
        # Determiners
        if word_lower in self.determiners:
            return 'DET'
        
        # Pronouns
        if word_lower in self.pronouns:
            return 'PRON'
        
        # Prepositions
        if word_lower in self.prepositions:
            return 'PREP'
        
        # Conjunctions
        if word_lower in self.conjunctions:
            return 'CONJ'
        
        # Modals
        if word_lower in self.modals:
            return 'MODAL'
        
        # Be verbs
        if word_lower in self.be_verbs:
            return 'VERB'
        
        # Have verbs
        if word_lower in self.have_verbs:
            return 'VERB'
        
        # Numbers
        if word.isdigit() or re.match(r'^\d+(\.\d+)?$', word):
            return 'NUM'
        
        # Check endings for noun
        for ending in self.noun_endings:
            if word_lower.endswith(ending):
                return 'NOUN'
        
        # Check endings for adjective
        for ending in self.adj_endings:
            if word_lower.endswith(ending):
                return 'ADJ'
        
        # Check for -ly adverbs
        if word_lower.endswith('ly') and len(word) > 3:
            return 'ADV'
        
        # Check verb endings
        for ending in self.verb_endings:
            if word_lower.endswith(ending):
                return 'VERB'
        
        # Capitalized words (likely nouns)
        if word[0].isupper() and prev_tag != 'DET':
            return 'NOUN'
        
        # Default: assume noun
        return 'NOUN'
    
    def tag_sentence(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tag all words in a sentence
        
        Returns:
            List of (word, tag) tuples
        """
        # Tokenize
        words = re.findall(r'\b\w+\b|[^\w\s]', sentence)
        
        tagged = []
        prev_tag = None
        
        for word in words:
            if word.strip():  # Skip empty strings
                tag = self.tag_word(word, prev_tag)
                tagged.append((word, tag))
                prev_tag = tag
        
        return tagged


# ============================================================================
# GRAMMAR CORRECTOR
# ============================================================================

class GrammarCorrector:
    """
    Corrects grammatical errors in text using rule-based approaches
    """
    
    def __init__(self):
        self.pos_tagger = POSTagger()
        
        # Singular/plural forms
        self.singular_verbs = {'is', 'was', 'has', 'does'}
        self.plural_verbs = {'are', 'were', 'have', 'do'}
        
        self.singular_pronouns = {'he', 'she', 'it', 'this', 'that'}
        self.plural_pronouns = {'they', 'we', 'these', 'those'}
        
        # Articles
        self.vowels = set('aeiouAEIOU')

        self.legal_head_nouns = {
            'court', 'appellant', 'respondent', 'accused', 'defendant',
            'plaintiff', 'judge', 'prosecution', 'petitioner', 'complainant'
        }

        self.copula_trigger_adjs = {
            'guilty', 'innocent', 'present', 'absent',
            'responsible', 'liable', 'available'
        }
    
    def correct_article(self, article: str, next_word: str) -> str:
        """
        Correct article usage (a/an)
        
        Rules:
        - Use 'an' before vowel sounds
        - Use 'a' before consonant sounds
        """
        if article.lower() not in ['a', 'an']:
            return article
        
        if not next_word:
            return article
        
        # Check first letter of next word
        first_char = next_word[0]
        
        # Special cases
        if next_word.lower().startswith('uni'):
            return 'a'  # university, uniform
        if next_word.lower().startswith('hon'):
            return 'an'  # honor, honest
        
        # General rule
        if first_char in self.vowels:
            return 'an'
        else:
            return 'a'
    
    def correct_subject_verb_agreement(self, subject: str, verb: str) -> str:
        """
        Ensure subject-verb agreement
        
        Rules:
        - Singular subjects need singular verbs
        - Plural subjects need plural verbs
        """
        subject_lower = subject.lower()
        verb_lower = verb.lower()
        
        # Pronouns
        singular_pronouns = {'he', 'she', 'it', 'this', 'that'}
        plural_pronouns = {'they', 'we', 'these', 'those'}
        
        # Check if subject is singular or plural
        is_singular = (
            subject_lower in singular_pronouns or
            not subject_lower.endswith('s')  # Simple heuristic
        )
        
        # Correct be verbs
        if verb_lower in ['is', 'are', 'was', 'were']:
            if is_singular:
                if verb_lower in ['are', 'were']:
                    return 'was' if verb_lower == 'were' else 'is'
            else:
                if verb_lower in ['is', 'was']:
                    return 'were' if verb_lower == 'was' else 'are'
        
        # Correct have verbs
        if verb_lower in ['has', 'have']:
            if is_singular:
                return 'has'
            else:
                return 'have'
        
        # Correct do verbs
        if verb_lower in ['does', 'do']:
            if is_singular:
                return 'does'
            else:
                return 'do'
        
        return verb
    
    def fix_capitalization(self, text: str) -> str:
        """
        Fix capitalization errors
        - Capitalize first word of sentence
        - Lowercase other words (except proper nouns)
        """
        sentences = re.split(r'([.!?]+)', text)
        
        result = []
        for i, part in enumerate(sentences):
            if i % 2 == 0:  # Text part (not punctuation)
                words = part.split()
                if words:
                    # Capitalize first word
                    words[0] = words[0].capitalize()
                    result.append(' '.join(words))
            else:  # Punctuation
                result.append(part)
        
        return ''.join(result)
    
    def _guess_copula(self, subject: str, use_past: bool = True) -> str:
        
        subj = subject.lower()
        
        # Decide if subject is singular or plural (very simple heuristic)
        is_singular = (
            subj in self.singular_pronouns or
            (not subj.endswith('s'))  # e.g., 'court', 'defendant'
        )
        
        if use_past:
            return 'was' if is_singular else 'were'
        else:
            return 'is' if is_singular else 'are'

    
    def remove_redundant_words(self, text: str) -> str:
        """
        Remove duplicate consecutive words
        """
        words = text.split()
        
        if not words:
            return text
        
        # Remove consecutive duplicates
        result = [words[0]]
        for i in range(1, len(words)):
            if words[i].lower() != words[i-1].lower():
                result.append(words[i])
        
        return ' '.join(result)
    
    def fix_spacing(self, text: str) -> str:
        """
        Fix spacing issues around punctuation
        """
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        
        # Add space after punctuation (if not already there)
        text = re.sub(r'([.,!?;:])([^\s])', r'\1 \2', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def insert_missing_copula(self, text: str) -> str:
        
        text = text.strip()
        if not text:
            return text
        
        # Split by commas/semicolons into rough clauses
        clause_seps = r'([,;])'
        parts = re.split(clause_seps, text)
        # parts will be like [clause, ',', clause, ',', ...]
        
        new_parts = []
        
        # Decide tense preference globally (same logic as tense checker)
        words = text.split()
        past_count = sum(
            1 for w in words
            if w.lower() in ['was', 'were', 'had'] or w.lower().endswith('ed')
        )
        present_count = sum(
            1 for w in words
            if w.lower() in ['is', 'are', 'has', 'have']
        )
        use_past = past_count >= present_count  # default to past
        
        i = 0
        while i < len(parts):
            clause = parts[i]
            
            # If this is a separator (',' or ';'), just keep it
            if clause in {',', ';'}:
                new_parts.append(clause)
                i += 1
                continue
            
            # POS-tag this clause
            tagged = self.pos_tagger.tag_sentence(clause)
            
            # If clause already has a verb, do nothing to this clause
            has_verb = any(tag == 'VERB' for _, tag in tagged)
            if not tagged or has_verb:
                new_parts.append(clause)
                i += 1
                continue
            
            # Try to insert at most one copula in this clause
            inserted = False
            tokens = [w for w, _ in tagged]
            tags = [t for _, t in tagged]
            
            new_tokens = []
            j = 0
            while j < len(tokens):
                word = tokens[j]
                tag = tags[j]
                new_tokens.append(word)
                
                if (not inserted
                    and tag in ('NOUN', 'PRON')
                    and j + 1 < len(tokens)):
                    
                    next_word = tokens[j + 1]
                    next_tag = tags[j + 1]
                    next_lower = next_word.lower()
                    
                    # Only trigger when the next word is an adjective
                    # in our 'copula_trigger_adjs' list
                    if next_tag == 'ADJ' and next_lower in self.copula_trigger_adjs:
                        copula = self._guess_copula(subject=word, use_past=use_past)
                        new_tokens.append(copula)
                        inserted = True
                
                j += 1
            
            new_clause = ' '.join(new_tokens)
            new_parts.append(new_clause)
            i += 1
        
        # Rejoin clauses with their separators
        return ''.join(new_parts)



    
    def ensure_sentence_ending(self, text: str) -> str:
        """
        Ensure sentence ends with proper punctuation
        """
        text = text.strip()
        
        if not text:
            return text
        
        # Add period if missing
        if text[-1] not in '.!?':
            text += '.'
        
        return text
    
    def add_legal_noun_articles(self, text: str) -> str:
       
        tokens = text.split()
        if not tokens:
            return text
        
        new_tokens = []
        for idx, tok in enumerate(tokens):
            lower = tok.lower()
            
            # Case 1: sentence starts with a bare legal noun: 'Court', 'Appellant', ...
            if idx == 0 and lower in self.legal_head_nouns:
                # Insert capitalized 'The' at the start
                new_tokens.append('The')
                new_tokens.append(tok.lower())  # 'court', 'appellant'
                continue
            
            # Case 2: internal legal noun without determiner/pronoun/preposition before it
            if lower in self.legal_head_nouns and idx > 0:
                prev = tokens[idx - 1].lower()
                if prev not in self.pos_tagger.determiners and \
                   prev not in self.pos_tagger.pronouns and \
                   prev not in self.pos_tagger.prepositions:
                    new_tokens.append('the')
                    new_tokens.append(lower)
                    continue
            
            # Default: keep token as is
            new_tokens.append(tok)
        
        return ' '.join(new_tokens)

    
    def correct_tense_consistency(self, text: str) -> str:
        """
        Attempt to maintain consistent tense throughout text
        Uses majority voting
        """
        words = text.split()
        
        # Count past vs present tense verbs
        past_count = 0
        present_count = 0
        
        for word in words:
            word_lower = word.lower()
            if word_lower in ['was', 'were', 'had']:
                past_count += 1
            elif word_lower in ['is', 'are', 'has', 'have']:
                present_count += 1
            elif word_lower.endswith('ed'):
                past_count += 1
        
        # Determine dominant tense
        use_past = past_count > present_count
        
        # Convert verbs to dominant tense
        result = []
        for word in words:
            word_lower = word.lower()
            
            if use_past:
                # Convert to past tense
                if word_lower == 'is':
                    result.append('was')
                elif word_lower == 'are':
                    result.append('were')
                elif word_lower == 'has' or word_lower == 'have':
                    result.append('had')
                else:
                    result.append(word)
            else:
                # Convert to present tense
                if word_lower == 'was':
                    result.append('is')
                elif word_lower == 'were':
                    result.append('are')
                elif word_lower == 'had':
                    result.append('has')
                else:
                    result.append(word)
        
        return ' '.join(result)


# ============================================================================
# SUMMARY REFINER - Main Class
# ============================================================================

class SummaryRefiner:
    """
    Main class for refining abstractive summaries
    Combines all grammar correction techniques
    """
    
    def __init__(self):
        self.corrector = GrammarCorrector()
        self.pos_tagger = POSTagger()
    
    def refine_summary(self, summary: str, verbose: bool = False) -> str:
       
        if verbose:
            print(f"\n{'='*60}")
            print(f"REFINING SUMMARY")
            print(f"{'='*60}")
            print(f"\nOriginal: {summary}")
        
        original = summary
        
        # Step 1: Basic cleanup
        summary = summary.strip()
        
        # Step 2: Remove redundant words
        summary = self.corrector.remove_redundant_words(summary)
        if verbose and summary != original:
            print(f"\nAfter redundancy removal: {summary}")
        
        # Step 3: Fix spacing
        summary = self.corrector.fix_spacing(summary)
        
        # Step 4: Fix capitalization
        summary = self.corrector.fix_capitalization(summary)
        if verbose:
            print(f"\nAfter capitalization fix: {summary}")
        
        # Step 5: Ensure sentence ending
        summary = self.corrector.ensure_sentence_ending(summary)
        #5.1 for was/were
        summary = self.corrector.insert_missing_copula(summary)
        
        # 5.2: Add missing 'the' before legal nouns
        summary = self.corrector.add_legal_noun_articles(summary)
        
        # Step 6: POS-based refinement
        summary = self._pos_based_refinement(summary, verbose)
        
        # Step 7: Tense consistency
        summary = self.corrector.correct_tense_consistency(summary)
        if verbose:
            print(f"\nAfter tense correction: {summary}")
        
        # Step 8: Final cleanup
        summary = self.corrector.fix_spacing(summary)
        
        if verbose:
            print(f"\nFinal refined: {summary}")
            print(f"{'='*60}\n")
        
        return summary
    
    def _pos_based_refinement(self, text: str, verbose: bool = False) -> str:
        """
        Apply POS-based grammar corrections
        """
        # Tag the sentence
        tagged = self.pos_tagger.tag_sentence(text)
        
        if verbose:
            print(f"\nPOS Tags: {[(w, t) for w, t in tagged]}")
        
        # Apply corrections based on POS patterns
        corrected_words = []
        
        for i, (word, tag) in enumerate(tagged):
            corrected_word = word
            
            # Article correction (a/an)
            if tag == 'DET' and word.lower() in ['a', 'an']:
                if i + 1 < len(tagged):
                    next_word = tagged[i + 1][0]
                    corrected_word = self.corrector.correct_article(word, next_word)
            
            # Subject-verb agreement
            if tag == 'VERB' and i > 0:
                prev_word = tagged[i - 1][0]
                if tagged[i - 1][1] in ['NOUN', 'PRON']:
                    corrected_word = self.corrector.correct_subject_verb_agreement(
                        prev_word, word
                    )
            
            corrected_words.append(corrected_word)
        
        return ' '.join(corrected_words)
    
    def refine_multiple_summaries(self, summaries: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Refine multiple summaries
        
        Args:
            summaries: List of dicts with 'case_number' and 'summary' keys
            
        Returns:
            List of dicts with added 'refined_summary' key
        """
        refined_results = []
        
        for item in summaries:
            case_num = item.get('case_number', 'Unknown')
            summary = item.get('summary', '')
            
            print(f"\n📄 Processing Case {case_num}...")
            
            refined = self.refine_summary(summary, verbose=False)
            
            result = {
                'case_number': case_num,
                'original_summary': summary,
                'refined_summary': refined,
                'word_count_before': len(summary.split()),
                'word_count_after': len(refined.split())
            }
            
            refined_results.append(result)
            
            print(f"   Original: {summary}")
            print(f"   Refined:  {refined}")
        
        return refined_results


# ============================================================================
# MAIN TESTING
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("TESTING GRAMMAR CORRECTION MODULE")
    print("="*60)
    
    # Test summaries (examples with grammatical errors)
    test_summaries = [
        {
            'case_number': 'Case001',
            'summary': 'court judge law case government act rule verdict appeal section'
        },
        {
            'case_number': 'Case002',
            'summary': 'The defendant defendant was found guilty guilty of theft theft.'
        },
        {
            'case_number': 'Case003',
            'summary': 'plaintiff law case trial verdict court'
        }
    ]
    
    # Initialize refiner
    refiner = SummaryRefiner()
    
    # Refine summaries
    print("\n🔧 Refining summaries...\n")
    refined_results = refiner.refine_multiple_summaries(test_summaries)
    
    # Print summary
    print("\n" + "="*60)
    print("REFINEMENT SUMMARY")
    print("="*60)
    
    for result in refined_results:
        print(f"\n📄 {result['case_number']}")
        print(f"   Words: {result['word_count_before']} → {result['word_count_after']}")
    
    print("\n✅ Grammar correction module working!")
    print("="*60)