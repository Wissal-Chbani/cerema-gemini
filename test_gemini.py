"""
EXTRACTEUR MARITIME - GEMINI API
Rapide, précis, fiable
"""

import json
import os
from datetime import datetime
from dotenv import load_dotenv
import chardet
from google import genai

class GeminiMaritimeExtractor:
    """
    Extracteur utilisant Gemini API
    """
    
    def __init__(self):
        # Charger clé API
        load_dotenv()
        api_key = os.getenv('GEMINI_API_KEY')
        
        if not api_key:
            raise ValueError("❌ GEMINI_API_KEY non trouvée dans .env")
        
        # Configurer Gemini
        self.client = genai.Client(api_key=api_key)
        
        # Modèle recommandé: gemini-2.5-flash
        self.model_name = "models/gemini-2.5-flash"
        
        print(f"✅ Gemini configuré: {self.model_name}")
    
    def create_extraction_prompt(self, document_text):
        """
        Prompt optimisé pour Gemini
        """
        return f"""Tu es un expert en extraction de données maritimes françaises.

Extrais TOUTES les aides à la navigation de ce document.

DOCUMENT:
{document_text}

INSTRUCTIONS:
1. Identifie le type de document (arrêté, décision ministérielle, courrier)
2. Extrais CHAQUE aide à la navigation mentionnée
3. Pour chaque aide, extrais TOUS les détails disponibles
4. Si l'OCR est corrompu (ex: "ouée" → "Bouée"), corrige-le
5. Si c'est un tableau, parse TOUTES les lignes (même 50+)

RÉPONDS UNIQUEMENT AVEC CE JSON (pas de texte avant/après):
{{
  "type_document": "arrete_prefectoral|decision_ministerielle|courrier_administratif",
  "date_decision": "YYYY-MM-DD ou null",
  "reference": "référence administrative ou null",
  "zone": "zone géographique",
  "nombre_aides": nombre_total,
  "aides_navigation": [
    {{}}
  ]
}}

RÈGLES CRITIQUES:
- Si une info n'existe pas: null (pas de chaîne vide)
- N'INVENTE RIEN, extrais seulement ce qui est écrit
- Pour les tableaux: extrais TOUTES les lignes, pas un échantillon
- Les coordonnées GPS peuvent être corrompues: corrige-les au mieux
- Nettoie les noms corrompus par OCR
"""
    
    def extract(self, document_text, verbose=True):
        """
        Extraction avec Gemini
        """
        if verbose:
            print(f"📄 Document: {len(document_text)} caractères")
            print("🔄 Envoi à Gemini...")
        
        start_time = datetime.now()
        
        try:
            prompt = self.create_extraction_prompt(document_text)
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            
            elapsed = (datetime.now() - start_time).total_seconds()
            
            if verbose:
                print(f"✅ Réponse reçue en {elapsed:.1f}s")
            
            content = self.clean_json_response(response.text)
            result = json.loads(content)
            
            # Enrichir avec métadonnées
            result['extraction_metadata'] = {
                'method': 'gemini_api',
                'model': self.model_name,
                'extraction_date': datetime.now().isoformat(),
                'extraction_time_seconds': elapsed,
                'aides_extraites': len(result.get('aides_navigation', []))
            }
            
            if verbose:
                print(f"📊 Trouvé: {len(result.get('aides_navigation', []))} aides")
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"\n❌ ERREUR JSON: {e}")
            print(f"Position: {e.pos}, Ligne: {e.lineno}")
            print(f"\nContexte: {content[max(0, e.pos-100):e.pos+100]}")
            return None
        except Exception as e:
            print(f"\n❌ ERREUR: {type(e).__name__}: {e}")
            return None
    
    def clean_json_response(self, content):
        """
        Nettoie la réponse pour extraire le JSON pur
        """
        if '```json' in content:
            content = content.split('```json')[1].split('```')[0]
        elif '```' in content:
            parts = content.split('```')
            if len(parts) >= 2:
                content = parts[1]
        if '{' in content:
            content = content[content.index('{'):]
        if '}' in content:
            content = content[:content.rindex('}')+1]
        return content.strip()
    
    def extract_from_file(self, file_path, verbose=True):
        """
        Extraction depuis fichier avec détection automatique d'encodage
        """
        if verbose:
            print(f"\n{'='*60}\n📂 Fichier: {os.path.basename(file_path)}\n{'='*60}\n")
        
        try:
            # Détecter l'encodage
            with open(file_path, 'rb') as f:
                raw = f.read()
                detected = chardet.detect(raw)
                encoding = detected['encoding']
                if verbose:
                    print(f"🔍 Encodage détecté : {encoding}")

            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
            return self.extract(content, verbose)
        except Exception as e:
            print(f"❌ Erreur lecture fichier: {e}")
            return None


# UTILISATION
if __name__ == "__main__":
    extractor = GeminiMaritimeExtractor()
    test_file = 'fichier.txt'
    
    if not os.path.exists(test_file):
        print(f"❌ Fichier non trouvé: {test_file}")
    else:
        result = extractor.extract_from_file(test_file)
        if result:
            print(json.dumps(result, indent=2, ensure_ascii=False))