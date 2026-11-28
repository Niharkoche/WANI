import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

def get_classes(): 
    with open(CONFIG_PATH, encoding="utf-8") as f: 
        config = json.load(f) 
    classes = config['classes']
    assert len(classes) > 0, 'You need to specify classes inside of config.json e.g. {"classes":["hello", "iloveyou", "hola"]}'
    return classes         

def get_colors(): 
    with open(CONFIG_PATH, encoding="utf-8") as f: 
        config = json.load(f) 
    classes = config['classes'] 
    colors = config['colors']
    assert len(colors) > 0, 'You need to specify colors in RGB inside of config.json e.g. {"colors":[[131, 193, 103], [240, 172, 95]]}'
    assert len(classes) == len(colors), f'Please specify one color per class. You have {len(colors)} colours and {len(classes)} classes'
    return colors

def get_phrases():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)
    phrases = config.get('phrases', {})
    assert isinstance(phrases, dict), 'Optional "phrases" inside config.json must be an object mapping class names to spoken text.'
    return phrases
    
    
if __name__ == '__main__': 
    classes = get_classes()
    print(classes) 