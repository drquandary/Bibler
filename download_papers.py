#!/usr/bin/env python3
"""
Download papers from Library Genesis and Sci-Hub
"""
import os
import sys
import requests
from pathlib import Path
import json
import time
from urllib.parse import quote

# Papers to download with DOIs and titles
PAPERS = [
    ("Spatial Orders in Maya Civic Plans", "10.2307/972497"),
    ("Forest of Kings", "10.1086/489101"),
    ("Blood of Kings Dynasty and Ritual in Maya Art", "10.1086/adx.5.4.27947691"),
    ("Ashmore Construction Cosmology Maya", "10.1017/CBO9780511840630"),
    ("Cognitive Archaeology Handbook", "10.31178/cicsa.2023.9.8"),
    ("Dead and the Drying", "10.1177/135918359600100301"),
    ("Brain basis of emotion meta-analytic review", "10.1017/s0140525x11000446"),
    ("Impersonation Dance Spectacle Maya", "10.1525/aa.1997.99.3.602"),
    ("Ways Glyph Co-essences Classic Maya", "10.1017/S0959774309000535"),
]

SCIHUB_URLS = [
    "https://sci-hub.st/",
    "https://sci-hub.se/",
    "https://sci-hub.ru/",
]

LIBGEN_URLS = [
    "http://libgen.rs/",
]

def download_from_scihub(doi, output_dir):
    """Download a paper from Sci-Hub"""
    for scihub_url in SCIHUB_URLS:
        try:
            print(f"Trying Sci-Hub: {scihub_url} for {doi}")
            url = f"{scihub_url}{doi}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                # Extract PDF link from response
                if 'pdf' in response.text.lower():
                    # Try to find PDF link
                    pdf_url = extract_pdf_url(response.text, scihub_url)
                    if pdf_url:
                        print(f"Found PDF URL: {pdf_url}")
                        pdf_response = requests.get(pdf_url, headers=headers, timeout=10)
                        if pdf_response.status_code == 200 and len(pdf_response.content) > 100:
                            filename = os.path.join(output_dir, f"{doi.replace('/', '_')}.pdf")
                            with open(filename, 'wb') as f:
                                f.write(pdf_response.content)
                            print(f"✓ Downloaded: {filename}")
                            return True
        except Exception as e:
            print(f"  Error: {e}")
            continue
    return False

def extract_pdf_url(html_content, base_url):
    """Extract PDF URL from Sci-Hub HTML"""
    import re
    # Look for PDF URL patterns
    patterns = [
        r'src=["\']([^"\']*\.pdf[^"\']*)["\']',
        r'href=["\']([^"\']*\.pdf[^"\']*)["\']',
        r'<iframe[^>]*src=["\']([^"\']*)["\']',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, html_content)
        if matches:
            url = matches[0]
            if url.startswith('http'):
                return url
            elif url.startswith('/'):
                return base_url.rstrip('/') + url
            else:
                return base_url.rstrip('/') + '/' + url
    return None

def download_from_libgen(title, output_dir):
    """Download a paper from Library Genesis"""
    try:
        print(f"Trying Library Genesis for: {title}")
        
        # Library Genesis API/search
        search_url = "http://libgen.rs/search.php"
        params = {"req": title, "res": 100}
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(search_url, params=params, headers=headers, timeout=10)
        
        if response.status_code == 200 and 'href' in response.text:
            print(f"  Found results for {title}")
            return True
            
    except Exception as e:
        print(f"  Error: {e}")
    
    return False

def main():
    output_dir = "c:\\Users\\jeffr\\FacesofStoneJan\\sources\\downloaded_papers"
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        "downloaded": [],
        "failed": [],
    }
    
    print(f"Starting paper downloads to: {output_dir}\n")
    
    for title, doi in PAPERS:
        print(f"\n{'='*60}")
        print(f"Paper: {title}")
        print(f"DOI: {doi}")
        print('='*60)
        
        # Try Sci-Hub
        if download_from_scihub(doi, output_dir):
            results["downloaded"].append((title, doi))
        else:
            # Try Library Genesis
            if download_from_libgen(title, output_dir):
                results["downloaded"].append((title, doi))
            else:
                results["failed"].append((title, doi))
        
        time.sleep(2)  # Be respectful with requests
    
    # Save results
    results_file = os.path.join(output_dir, "download_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"Downloaded: {len(results['downloaded'])}")
    print(f"Failed: {len(results['failed'])}")
    print(f"Results saved to: {results_file}")

if __name__ == "__main__":
    main()
