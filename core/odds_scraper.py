"""
SportyBet Odds Scraper - Scrapes real-time odds from SportyBet Nigeria
"""
import asyncio
import aiohttp
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException, StaleElementReferenceException
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

@dataclass
class OddsData:
    """Data structure for betting odds"""
    match_id: str
    home_team: str
    away_team: str
    league: str
    match_time: datetime
    home_win_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_win_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    over_1_5_odds: Optional[float] = None
    under_1_5_odds: Optional[float] = None
    over_3_5_odds: Optional[float] = None
    under_3_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None
    btts_no_odds: Optional[float] = None
    home_over_1_5_odds: Optional[float] = None
    away_over_1_5_odds: Optional[float] = None
    both_teams_over_0_5_odds: Optional[float] = None
    handicap_odds: Dict[str, float] = None
    correct_score_odds: Dict[str, float] = None
    first_half_odds: Dict[str, float] = None
    scraped_at: datetime = None

    def __post_init__(self):
        if self.handicap_odds is None:
            self.handicap_odds = {}
        if self.correct_score_odds is None:
            self.correct_score_odds = {}
        if self.first_half_odds is None:
            self.first_half_odds = {}
        if self.scraped_at is None:
            self.scraped_at = datetime.now()

class APIFootballOddsScraper:
    """Fetches odds from API-Football (API-Sports) via RapidAPI.
    Returns OddsData list for a given day (today/tomorrow).
    """

    BASE_URL = "https://api-football-v1.p.rapidapi.com/v3/odds"

    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={
                "X-RapidAPI-Key": getattr(self.config, "RAPIDAPI_KEY", ""),
                "X-RapidAPI-Host": "api-football-v1.p.rapidapi.com",
                "Accept": "application/json",
                "User-Agent": "FootballPredictBot/1.0"
            }
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def scrape_today_matches(self) -> List[OddsData]:
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        return await self._fetch_odds_for_date(date_str)

    async def scrape_tomorrow_matches(self) -> List[OddsData]:
        date_str = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
        return await self._fetch_odds_for_date(date_str)

    async def _fetch_odds_for_date(self, date_str: str) -> List[OddsData]:
        if not getattr(self.config, "RAPIDAPI_KEY", None):
            self.logger.warning("RAPIDAPI_KEY not set; API-Football odds unavailable")
            return []

        odds_list: List[OddsData] = []
        params = {"date": date_str}
        bookmaker_id = getattr(self.config, "API_FOOTBALL_BOOKMAKER", 0) or 0
        if bookmaker_id:
            params["bookmaker"] = bookmaker_id

        try:
            async with (self.session or aiohttp.ClientSession()) as sess:
                # If used outside context manager
                if self.session is None:
                    self.session = sess
                async with sess.get(self.BASE_URL, params=params) as resp:
                    if resp.status != 200:
                        self.logger.warning(f"API-Football odds HTTP {resp.status} for {date_str}")
                        return []
                    payload = await resp.json()
        except Exception as e:
            self.logger.error(f"Error fetching API-Football odds: {e}")
            return []

        try:
            items = payload.get("response", []) if isinstance(payload, dict) else []
            for item in items:
                try:
                    fixture = item.get("fixture", {})
                    league = item.get("league", {})
                    bookmakers = item.get("bookmakers", []) or item.get("bookmaker", [])

                    match_time = self._parse_iso_datetime(fixture.get("date"))
                    home_team = (item.get("teams", {}) or {}).get("home", {}).get("name")
                    away_team = (item.get("teams", {}) or {}).get("away", {}).get("name")
                    league_name = league.get("name") or "Unknown"

                    if not home_team or not away_team:
                        # Some payloads nest teams under fixture.teams
                        teams = (fixture.get("teams") or {})
                        home_team = home_team or (teams.get("home", {}) or {}).get("name")
                        away_team = away_team or (teams.get("away", {}) or {}).get("name")

                    if not (home_team and away_team and match_time):
                        continue

                    odds = OddsData(
                        match_id=f"{home_team}_{away_team}_{match_time.strftime('%Y%m%d_%H%M')}",
                        home_team=home_team,
                        away_team=away_team,
                        league=league_name,
                        match_time=match_time,
                    )

                    # Parse markets across bookmakers and pick best odds per market
                    aggregate = self._aggregate_markets(bookmakers)
                    odds.home_win_odds = aggregate.get("home")
                    odds.draw_odds = aggregate.get("draw")
                    odds.away_win_odds = aggregate.get("away")
                    odds.over_2_5_odds = aggregate.get("over_2_5")
                    odds.under_2_5_odds = aggregate.get("under_2_5")
                    odds.btts_yes_odds = aggregate.get("btts_yes")
                    odds.btts_no_odds = aggregate.get("btts_no")

                    odds_list.append(odds)
                except Exception as ie:
                    self.logger.debug(f"Skipping odds item parse error: {ie}")
                    continue

        except Exception as e:
            self.logger.error(f"Error parsing API-Football odds payload: {e}")
            return []

        self.logger.info(f"Fetched {len(odds_list)} odds entries for {date_str} from API-Football")
        return odds_list

    def _aggregate_markets(self, bookmakers: List[dict]) -> Dict[str, Optional[float]]:
        """Aggregate relevant markets across bookmakers. If a specific bookmaker
        was requested, API already filtered; else we take the best available.
        """
        out = {
            "home": None, "draw": None, "away": None,
            "over_2_5": None, "under_2_5": None,
            "btts_yes": None, "btts_no": None,
        }

        def update_best(key: str, val: Optional[float]):
            if val is None:
                return
            if out[key] is None or val > out[key]:
                out[key] = val

        for bk in bookmakers or []:
            bets = bk.get("bets") or bk.get("markets") or []
            for bet in bets:
                name = (bet.get("name") or "").lower()
                values = bet.get("values") or []

                # Match Winner / 1x2
                if "winner" in name or "1x2" in name or name == "match winner":
                    for v in values:
                        val = self._to_float(v.get("odd"))
                        choice = (v.get("value") or v.get("label") or "").lower()
                        if choice in ("1", "home"):
                            update_best("home", val)
                        elif choice in ("x", "draw"):
                            update_best("draw", val)
                        elif choice in ("2", "away"):
                            update_best("away", val)

                # Goals Over/Under 2.5
                if "over/under" in name or "goals" in name:
                    for v in values:
                        val = self._to_float(v.get("odd"))
                        label = (v.get("value") or v.get("label") or "").lower()
                        if "over 2.5" in label:
                            update_best("over_2_5", val)
                        if "under 2.5" in label:
                            update_best("under_2_5", val)

                # Both Teams To Score
                if "both" in name and ("score" in name or "to score" in name):
                    for v in values:
                        val = self._to_float(v.get("odd"))
                        label = (v.get("value") or v.get("label") or "").lower()
                        if label in ("yes", "both teams to score - yes"):
                            update_best("btts_yes", val)
                        if label in ("no", "both teams to score - no"):
                            update_best("btts_no", val)

        return out

    def _parse_iso_datetime(self, s: Optional[str]) -> Optional[datetime]:
        try:
            if not s:
                return None
            # Ensure timezone-aware UTC
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt
        except Exception:
            return None

    def _to_float(self, s: Optional[str]) -> Optional[float]:
        try:
            if s is None:
                return None
            return float(str(s))
        except Exception:
            return None

class SportyBetScraper:
    """Scrapes odds from SportyBet Nigeria"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.base_url = config.SPORTYBET_BASE_URL
        self.session = None
        self.driver = None
        
        # SportyBet specific URLs
        self.urls = {
            'football': f"{self.base_url}/sport/football",
            'live': f"{self.base_url}/sport/football/live",
            'today': f"{self.base_url}/sport/football/today",
            'tomorrow': f"{self.base_url}/sport/football/tomorrow",
        }
        
        # Common selectors for SportyBet
        self.selectors = {
            'match_container': '.m-table-row',
            'team_names': '.m-table-cell .team-name',
            'odds_container': '.m-table-cell.odds',
            'match_time': '.m-table-cell.time',
            'league_name': '.league-name',
            'more_markets': '.more-markets-btn',
            'odds_value': '.odds-value',
        }
    
    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
            }
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
        if self.driver:
            self.driver.quit()
    
    def _setup_selenium_driver(self) -> webdriver.Chrome:
        """Setup Selenium Chrome driver with appropriate options"""
        chrome_options = Options()
        # Headless toggle from config
        if getattr(self.config, 'SPORTYBET_HEADLESS', True):
            chrome_options.add_argument('--headless=new')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36')
        # Ensure resources are loaded (some environments default to blocking images/stylesheets)
        chrome_options.add_experimental_option("prefs", {
            "profile.managed_default_content_settings.images": 1,
            "profile.default_content_setting_values.notifications": 2,
            "profile.managed_default_content_settings.stylesheets": 1,
        })
        
        # Disable images and CSS for faster loading
        prefs = {
            "profile.managed_default_content_settings.images": 2,
            "profile.default_content_setting_values.notifications": 2,
            "profile.managed_default_content_settings.stylesheets": 2,
        }
        chrome_options.add_experimental_option("prefs", prefs)
        
        try:
            driver = webdriver.Chrome(options=chrome_options)
            driver.implicitly_wait(10)
            return driver
        except Exception as e:
            self.logger.error(f"Failed to setup Chrome driver: {e}")
            raise
    
    async def scrape_today_matches(self) -> List[OddsData]:
        """Scrape today's football matches and odds"""
        self.logger.info("Scraping today's matches from SportyBet")
        
        try:
            # Try async scraping first (faster)
            odds_data = await self._scrape_with_aiohttp(self.urls['today'])
            
            if not odds_data:
                # Fallback to Selenium for dynamic content
                self.logger.info("Falling back to Selenium scraping")
                odds_data = await self._scrape_with_selenium(self.urls['today'])
            
            self.logger.info(f"Scraped {len(odds_data)} matches for today")
            return odds_data
            
        except Exception as e:
            self.logger.error(f"Error scraping today's matches: {e}")
            return []
    
    async def scrape_tomorrow_matches(self) -> List[OddsData]:
        """Scrape tomorrow's football matches and odds"""
        self.logger.info("Scraping tomorrow's matches from SportyBet")
        
        try:
            odds_data = await self._scrape_with_aiohttp(self.urls['tomorrow'])
            
            if not odds_data:
                odds_data = await self._scrape_with_selenium(self.urls['tomorrow'])
            
            self.logger.info(f"Scraped {len(odds_data)} matches for tomorrow")
            return odds_data
            
        except Exception as e:
            self.logger.error(f"Error scraping tomorrow's matches: {e}")
            return []
    
    async def scrape_live_matches(self) -> List[OddsData]:
        """Scrape live matches and odds"""
        self.logger.info("Scraping live matches from SportyBet")
        
        try:
            # Live matches usually require dynamic loading
            odds_data = await self._scrape_with_selenium(self.urls['live'])
            
            self.logger.info(f"Scraped {len(odds_data)} live matches")
            return odds_data
            
        except Exception as e:
            self.logger.error(f"Error scraping live matches: {e}")
            return []
    
    async def _scrape_with_aiohttp(self, url: str) -> List[OddsData]:
        """Fast scraping using aiohttp and BeautifulSoup"""
        odds_data = []
        
        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Parse matches from HTML
                    odds_data = self._parse_matches_from_soup(soup)
                    
        except Exception as e:
            self.logger.error(f"Error in aiohttp scraping: {e}")
        
        return odds_data
    
    async def _scrape_with_selenium(self, url: str) -> List[OddsData]:
        """Comprehensive scraping using Selenium for dynamic content"""
        odds_data = []
        
        try:
            # Initialize debug counters
            if not hasattr(self, '_debug_skip_count'):
                self._debug_skip_count = 0
            if not hasattr(self, '_debug_screenshot_taken'):
                self._debug_screenshot_taken = False
            if not self.driver:
                self.driver = self._setup_selenium_driver()
            
            self.driver.get(url)
            # Let SPA content settle a bit
            try:
                self.driver.implicitly_wait(10)
            except Exception:
                pass
            time.sleep(2)
            # Dump initial page source for debugging
            try:
                logs_dir = Path(getattr(self.config, 'LOG_FILE_PATH', 'logs/bot.log')).parent
                logs_dir.mkdir(parents=True, exist_ok=True)
                with open(logs_dir / 'sportybet_page.html', 'w', encoding='utf-8') as f:
                    f.write(self.driver.page_source)
            except Exception:
                pass
            # Handle possible consent/region modals
            try:
                self._handle_consent_modal()
            except Exception as ce:
                self.logger.debug(f"Consent modal handling: {ce}")
            
            # Wait for matches to load
            WebDriverWait(self.driver, 15).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.selectors['match_container']))
            )
            
            # Scroll to load more matches
            self._scroll_to_load_matches()
            
            # Parse matches
            odds_data = self._parse_matches_from_selenium()
            
        except TimeoutException:
            self.logger.warning("Timeout waiting for matches to load")
        except Exception as e:
            self.logger.error(f"Error in Selenium scraping: {e}")
        
        return odds_data

    def _handle_consent_modal(self):
        """Attempt to accept cookie/consent dialogs if present."""
        try:
            # Common consent buttons
            selectors = [
                '#onetrust-accept-btn-handler',
                '.ot-pc-accept-all',
                'button[aria-label*="Accept"]',
                'button:contains("Accept")',
                'button:contains("I agree")',
                'button:contains("I Accept")',
                '.cookie-accept, .cookies-accept, .consent-accept'
            ]
            for sel in selectors:
                try:
                    btns = self.driver.find_elements(By.CSS_SELECTOR, sel) if ':contains' not in sel else []
                    for b in btns:
                        if b.is_displayed():
                            b.click()
                            time.sleep(0.2)
                except Exception:
                    continue
            # Try JS query for text contains
            try:
                self.driver.execute_script("Array.from(document.querySelectorAll('button'))\
                    .filter(b=>/accept|agree/i.test(b.innerText))\
                    .forEach(b=>{try{b.click()}catch(e){}})")
                time.sleep(0.2)
            except Exception:
                pass
        except Exception:
            pass
    
    def _scroll_to_load_matches(self):
        """Scroll page to load more matches"""
        try:
            # Robust infinite-scroll with growth detection
            last_height = self.driver.execute_script("return document.body.scrollHeight")
            last_count = 0
            stagnant = 0
            max_passes = 20
            for i in range(max_passes):
                # Scroll to bottom
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(1.5)

                # Click any visible load-more style button if present
                try:
                    btns = self.driver.find_elements(
                        By.CSS_SELECTOR,
                        '.load-more, .show-more, .m-load-more, button[aria-label*="More" i]'
                    )
                    for b in btns:
                        try:
                            if b.is_displayed():
                                b.click()
                                time.sleep(1.5)
                                break
                        except Exception:
                            continue
                except Exception:
                    pass

                new_height = self.driver.execute_script("return document.body.scrollHeight")

                # Check match container count growth as a secondary signal
                try:
                    containers = self.driver.find_elements(
                        By.CSS_SELECTOR,
                        '.m-table-row.m-content-row.match-row, .match-row, .event-row'
                    )
                    new_count = len(containers)
                except Exception:
                    new_count = 0

                if new_height == last_height and new_count == last_count:
                    stagnant += 1
                else:
                    stagnant = 0

                last_height = new_height
                last_count = new_count

                # Stop if the page stopped growing for a couple of passes
                if stagnant >= 2:
                    break
        except Exception as e:
            self.logger.warning(f"Error during scrolling: {e}")
    
    def _parse_matches_from_soup(self, soup: BeautifulSoup) -> List[OddsData]:
        """Parse matches from BeautifulSoup object"""
        odds_data = []
        
        try:
            # Find match containers
            match_containers = soup.find_all('div', class_='match-row') or soup.find_all('tr', class_='match')
            
            for container in match_containers:
                try:
                    odds = self._extract_odds_from_container_soup(container)
                    if odds:
                        odds_data.append(odds)
                except Exception as e:
                    self.logger.warning(f"Error parsing match container: {e}")
                    continue
                    
        except Exception as e:
            self.logger.error(f"Error parsing matches from soup: {e}")
        
        return odds_data
    
    def _parse_matches_from_selenium(self) -> List[OddsData]:
        """Parse matches using Selenium WebDriver"""
        odds_data = []
        
        try:
            # Find match containers (be specific to avoid summary/meta nodes)
            match_containers = self.driver.find_elements(
                By.CSS_SELECTOR,
                '.m-table-row.m-content-row.match-row, .match-row, .event-row'
            )
            
            self.logger.info(f"Found {len(match_containers)} match containers")
            
            skipped = 0
            extracted = 0
            max_matches = int(getattr(self.config, 'SPORTYBET_MAX_MATCHES', 0) or 0)
            for idx, container in enumerate(match_containers):
                # Retry the entire container parse a few times to survive DOM refreshes
                for attempt in range(3):
                    try:
                        # Ensure visible content
                        try:
                            self.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", container)
                            time.sleep(0.05)
                        except Exception:
                            pass

                        # Quick pre-filter: ensure this container has a teams block to reduce false positives
                        try:
                            has_teams = bool(container.find_elements(By.CSS_SELECTOR, '.teams .home-team, .left-team-cell .teams .home-team, .teams .away-team'))
                        except Exception:
                            has_teams = False
                        if not has_teams:
                            self.logger.debug("Skipping non-match container lacking .teams block")
                            break  # not a match row; no need to retry

                        odds = self._extract_odds_from_container_selenium(container)
                        if odds:
                            odds_data.append(odds)
                            extracted += 1
                            # Stop early if we've reached the configured cap
                            if max_matches > 0 and extracted >= max_matches:
                                self.logger.info(f"Reached SPORTYBET_MAX_MATCHES={max_matches}; stopping early")
                                break

                        # Periodic progress
                        if extracted % 25 == 0 and extracted > 0:
                            self.logger.info(f"Parsed {extracted} matches so far...")
                        break  # success; leave retry loop
                    except StaleElementReferenceException:
                        # Re-locate the container by index and retry
                        try:
                            refreshed = self.driver.find_elements(
                                By.CSS_SELECTOR,
                                '.m-table-row.m-content-row.match-row, .match-row, .event-row'
                            )
                            if idx < len(refreshed):
                                container = refreshed[idx]
                            time.sleep(0.2)
                            continue
                        except Exception:
                            continue
                    except Exception as e:
                        skipped += 1
                        if skipped <= 5:
                            try:
                                snippet = container.get_attribute('outerHTML')
                                snippet = (snippet[:500] + '...') if snippet and len(snippet) > 500 else snippet
                            except Exception:
                                snippet = '<unavailable>'
                            self.logger.debug(f"Error parsing container #{idx}: {e}. HTML snippet: {snippet}")
                        break
            
            if extracted == 0:
                self.logger.warning("Parsed 0 odds entries from containers. Likely selector mismatch or dynamic content protection.")
            else:
                self.logger.info(f"Successfully parsed {extracted} odds entries from Selenium page")
        except Exception as e:
            self.logger.error(f"Error parsing matches from selenium: {e}")
        
        return odds_data
    
    def _extract_odds_from_container_selenium(self, container) -> Optional[OddsData]:
        """Extract odds data from a match container using Selenium"""
        try:
            # Extract team names (SportyBet DOM)
            team_elements = []
            try:
                home_el = container.find_element(By.CSS_SELECTOR, '.home-team')
                away_el = container.find_element(By.CSS_SELECTOR, '.away-team')
                team_elements = [home_el, away_el]
            except Exception:
                # fallback to broader selectors
                team_elements = container.find_elements(
                    By.CSS_SELECTOR,
                    ".home-team, .away-team, .team-name, .participant-name, .team, [class*='team-name'], [class*='teamName'], [class*='teams'] span"
                )
            if len(team_elements) < 2:
                # Fallback: attempt to deduce from text
                text_blob = ''
                try:
                    text_blob = container.text.strip()
                except Exception:
                    pass
                # Try simple split patterns
                home_team = away_team = None
                if ' vs ' in text_blob:
                    parts = text_blob.split(' vs ', 1)
                    if len(parts) == 2:
                        home_team, away_team = parts[0].splitlines()[0], parts[1].splitlines()[0]
                elif '\n' in text_blob:
                    lines = [ln.strip() for ln in text_blob.splitlines() if ln.strip()]
                    if len(lines) >= 2:
                        home_team, away_team = lines[0], lines[1]
                # JS-based fallback: try common name nodes
                if not home_team or not away_team:
                    try:
                        names = self.driver.execute_script(
                            "var el=arguments[0];var sels=['.team-name','[class*\\u003d\"team\"]','[data-team]','[data-home]','[data-away]'];var out=[];\n"
                            "sels.forEach(s=>el.querySelectorAll(s).forEach(n=>{var t=(n.innerText||n.textContent||'').trim();if(t) out.push(t);}));\n"
                            "return out;", container)
                        # Heuristic: pick first two distinct non-numeric strings
                        if names and len(names) >= 2:
                            cands = [n for n in names if not re.fullmatch(r"[\d.]+", n)]
                            if len(cands) >= 2:
                                home_team, away_team = cands[0], cands[1]
                    except Exception:
                        pass
                # Aggressive text aggregation + regex fallback
                if not home_team or not away_team:
                    try:
                        all_txt = self.driver.execute_script(
                            "var el=arguments[0];var s='';var it=document.createNodeIterator(el, NodeFilter.SHOW_TEXT);var n;while(n=it.nextNode()){var t=n.nodeValue.trim();if(t) s+=t+'\n';}return s;",
                            container)
                        if all_txt:
                            m = re.search(r"([A-Za-z&\-\.'\s]{3,50})\s*(?:vs|VS|v)\s*([A-Za-z&\-\.'\s]{3,50})", all_txt)
                            if m:
                                home_team = m.group(1).strip()
                                away_team = m.group(2).strip()
                    except Exception:
                        pass
                # Try clicking container to expand hidden content and retry once
                if (not home_team or not away_team):
                    try:
                        if container.is_displayed():
                            container.click()
                            time.sleep(0.3)
                            retry_txt = container.text.strip()
                            if ' vs ' in retry_txt:
                                parts = retry_txt.split(' vs ', 1)
                                if len(parts) == 2:
                                    home_team = home_team or parts[0].splitlines()[0]
                                    away_team = away_team or parts[1].splitlines()[0]
                    except Exception:
                        pass
                if not home_team or not away_team:
                    # Debug dump of the container HTML and a page screenshot (first few only)
                    try:
                        logs_dir = Path(getattr(self.config, 'LOG_FILE_PATH', 'logs/bot.log')).parent
                        logs_dir.mkdir(parents=True, exist_ok=True)
                        if self._debug_skip_count < 3:
                            html = container.get_attribute('outerHTML')
                            dump_path = logs_dir / f'sportybet_container_skip_{self._debug_skip_count+1}.html'
                            with open(dump_path, 'w', encoding='utf-8') as f:
                                f.write(html or '')
                            self._debug_skip_count += 1
                        if not self._debug_screenshot_taken:
                            shot_path = logs_dir / 'sportybet_page.png'
                            try:
                                self.driver.save_screenshot(str(shot_path))
                                self._debug_screenshot_taken = True
                            except Exception:
                                pass
                    except Exception:
                        pass
                    self.logger.debug("Skipping container: could not find team names via selectors or text fallback")
                    return None
            else:
                home_team = team_elements[0].text.strip()
                away_team = team_elements[1].text.strip()
            
            # Extract match time
            try:
                time_element = container.find_element(By.CSS_SELECTOR, '.clock-time, .time, .date, .match-time, [class*="time"], [class*="date"]')
                ttxt = time_element.text.strip()
                if not ttxt:
                    # JS fallback for hidden text
                    try:
                        ttxt = self.driver.execute_script("return (arguments[0].innerText||arguments[0].textContent||'').trim();", time_element)
                    except Exception:
                        ttxt = ''
                match_time = self._parse_match_time(ttxt)
            except NoSuchElementException:
                match_time = datetime.now()

            # Extract primary 1X2 odds from .m-outcome-odds (first market block)
            home_win_odds = draw_odds = away_win_odds = None
            try:
                odd_spans = container.find_elements(By.CSS_SELECTOR, '.m-market .m-outcome .m-outcome-odds')
                # Take the first three as 1X2 if present
                if len(odd_spans) >= 3:
                    def to_float(s):
                        try:
                            return float(s.replace(',', '').strip())
                        except Exception:
                            return None
                    home_win_odds = to_float(odd_spans[0].text)
                    draw_odds = to_float(odd_spans[1].text)
                    away_win_odds = to_float(odd_spans[2].text)
            except Exception:
                pass
            
            # Extract league
            try:
                league = ''
                # 1) In-container common selectors (quietly)
                try:
                    league_els = container.find_elements(
                        By.CSS_SELECTOR,
                        '.league, .league-name, .competition, .tournament, [class*="league"], [class*="tournament"]'
                    )
                    if league_els:
                        league = (league_els[0].text or '').strip()
                except Exception:
                    pass

                # 2) Nearest preceding header-like element (same page scope)
                if not league:
                    try:
                        league_el = container.find_element(
                            By.XPATH,
                            "preceding::*[contains(@class,'league') or contains(@class,'competition') or contains(@class,'tournament')][1]"
                        )
                        league = (league_el.text or '').strip()
                    except Exception:
                        pass

                # 3) Ancestor section that might carry the league title
                if not league:
                    try:
                        league_el = container.find_element(
                            By.XPATH,
                            "ancestor::*[contains(@class,'league') or contains(@class,'competition') or contains(@class,'category')][1]//*[self::h1 or self::h2 or self::span or self::div][string-length(normalize-space())>0]"
                        )
                        league = (league_el.text or '').strip()
                    except Exception:
                        pass

                # 4) Page-level generic fallbacks
                if not league:
                    try:
                        league_el = self.driver.find_element(
                            By.CSS_SELECTOR,
                            '.m-league-header, .af-sport-title, .category-title, .breadcrumb, .nav-title, .page-title, h1, h2'
                        )
                        league = (league_el.text or '').strip()
                    except Exception:
                        pass

                # Final fallback
                if not league:
                    league = 'Unknown'

                # Normalize excessive/multiline texts
                if '\n' in league:
                    league = league.split('\n', 1)[0].strip()
                # Clean leading artifacts like '?', bullets, arrows; and collapse spaces
                league = league.lstrip('?:•-—> ').strip()
                league = re.sub(r'\s+', ' ', league)
            except Exception:
                league = 'Unknown'
            
            odds_data = OddsData(
                match_id=f"{home_team}_{away_team}_{match_time.strftime('%Y%m%d_%H%M')}",
                home_team=home_team,
                away_team=away_team,
                league=league,
                match_time=match_time
            )
            
            # Extract 1X2 odds
            try:
                odds_elements = container.find_elements(By.CSS_SELECTOR, '.odds-value, .coef, .odd, [data-odds], [class*="odds"]')
                if len(odds_elements) >= 3:
                    odds_data.home_win_odds = self._parse_odds_value(odds_elements[0].text.strip())
                    odds_data.draw_odds = self._parse_odds_value(odds_elements[1].text.strip())
                    odds_data.away_win_odds = self._parse_odds_value(odds_elements[2].text.strip())
                else:
                    self.logger.debug("Container has <3 odds elements; skipping 1X2 parse")
            except Exception as e:
                self.logger.warning(f"Error extracting 1X2 odds: {e}")
            
            # Try to get more markets by clicking "More" button with retries for stale elements
            try:
                for _attempt in range(3):
                    try:
                        more_btns = container.find_elements(By.CSS_SELECTOR, '.more-markets, .more-odds, .expand, button[aria-label*="More" i]')
                        clicked = False
                        for btn in more_btns:
                            try:
                                if btn.is_displayed():
                                    btn.click()
                                    # wait a bit for expansion content to render
                                    time.sleep(0.8)
                                    clicked = True
                                    break
                            except StaleElementReferenceException:
                                # stale button; re-attempt outer loop
                                clicked = False
                                break
                            except Exception:
                                continue
                        if clicked:
                            # Extract additional odds from expanded area
                            try:
                                self._extract_additional_odds(container, odds_data)
                            except StaleElementReferenceException:
                                # Expansion changed DOM; retry outer loop
                                time.sleep(0.3)
                                continue
                            break  # success
                    except StaleElementReferenceException:
                        # Container went stale; small wait then retry
                        time.sleep(0.3)
                        continue
            except Exception as e:
                self.logger.warning(f"Error expanding more markets (non-fatal): {e}")
            
            return odds_data
            
        except Exception as e:
            self.logger.warning(f"Error extracting odds from selenium container: {e}")
            return None
    
    def _extract_additional_odds(self, container, odds_data: OddsData):
        """Extract additional betting markets from expanded container"""
        try:
            # Over/Under 2.5 goals
            try:
                for attempt in range(3):
                    try:
                        ou_elements = container.find_elements(By.XPATH, ".//*[contains(text(), 'Over 2.5') or contains(text(), 'Under 2.5')]")
                        for element in ou_elements:
                            try:
                                parent = element.find_element(By.XPATH, "./..")
                                odds_elem = parent.find_element(By.CSS_SELECTOR, '.odds-value, .coef')
                                odds_value = self._parse_odds_value(odds_elem.text.strip())
                                if 'Over 2.5' in element.text:
                                    odds_data.over_2_5_odds = odds_value
                                elif 'Under 2.5' in element.text:
                                    odds_data.under_2_5_odds = odds_value
                            except StaleElementReferenceException:
                                continue
                        break
                    except StaleElementReferenceException:
                        time.sleep(0.2)
                        continue
            except Exception as e:
                self.logger.debug(f"Error extracting O/U 2.5 odds: {e}")
            
            # Both Teams to Score
            try:
                for attempt in range(3):
                    try:
                        btts_elements = container.find_elements(By.XPATH, ".//*[contains(text(), 'Both Teams') or contains(text(), 'BTTS')]")
                        for element in btts_elements:
                            try:
                                parent = element.find_element(By.XPATH, "./..")
                                odds_elem = parent.find_element(By.CSS_SELECTOR, '.odds-value, .coef')
                                odds_value = self._parse_odds_value(odds_elem.text.strip())
                                if 'Yes' in element.text or 'Both Teams to Score' in element.text:
                                    odds_data.btts_yes_odds = odds_value
                                elif 'No' in element.text:
                                    odds_data.btts_no_odds = odds_value
                            except StaleElementReferenceException:
                                continue
                        break
                    except StaleElementReferenceException:
                        time.sleep(0.2)
                        continue
            except Exception as e:
                self.logger.debug(f"Error extracting BTTS odds: {e}")
                
        except Exception as e:
            self.logger.warning(f"Error extracting additional odds: {e}")
    
    def _parse_match_time(self, time_str: str) -> datetime:
        """Parse match time string to datetime object"""
        try:
            # Common time formats on SportyBet
            time_str = time_str.strip()
            
            # Handle "Today HH:MM" format
            if 'Today' in time_str:
                time_part = re.search(r'\d{2}:\d{2}', time_str)
                if time_part:
                    today = datetime.now().date()
                    time_obj = datetime.strptime(time_part.group(), '%H:%M').time()
                    return datetime.combine(today, time_obj)
            
            # Handle "Tomorrow HH:MM" format
            elif 'Tomorrow' in time_str:
                time_part = re.search(r'\d{2}:\d{2}', time_str)
                if time_part:
                    tomorrow = datetime.now().date() + timedelta(days=1)
                    time_obj = datetime.strptime(time_part.group(), '%H:%M').time()
                    return datetime.combine(tomorrow, time_obj)
            
            # Handle "DD/MM HH:MM" format
            elif re.match(r'\d{2}/\d{2} \d{2}:\d{2}', time_str):
                current_year = datetime.now().year
                return datetime.strptime(f"{current_year} {time_str}", '%Y %d/%m %H:%M')
            
            # Handle "HH:MM" format (assume today), even if extra text present
            elif re.search(r'\b\d{2}:\d{2}\b', time_str):
                m = re.search(r'\b\d{2}:\d{2}\b', time_str)
                today = datetime.now().date()
                time_obj = datetime.strptime(m.group(), '%H:%M').time()
                return datetime.combine(today, time_obj)
            
            # Default to current time if parsing fails
            return datetime.now()
            
        except Exception as e:
            self.logger.warning(f"Error parsing time '{time_str}': {e}")
            return datetime.now()
    
    def _parse_odds_value(self, odds_str: str) -> Optional[float]:
        """Parse odds string to float value"""
        try:
            # Remove any non-numeric characters except decimal point
            odds_clean = re.sub(r'[^\d.]', '', odds_str.strip())
            
            if odds_clean:
                odds_value = float(odds_clean)
                # Validate odds range
                if 1.01 <= odds_value <= 1000:
                    return odds_value
            
            return None
            
        except (ValueError, TypeError):
            return None
    
    async def scrape_specific_match_odds(self, home_team: str, away_team: str) -> Optional[OddsData]:
        """Scrape odds for a specific match"""
        self.logger.info(f"Scraping odds for {home_team} vs {away_team}")
        
        try:
            # Search for the match in today's and tomorrow's matches
            today_matches = await self.scrape_today_matches()
            tomorrow_matches = await self.scrape_tomorrow_matches()
            
            all_matches = today_matches + tomorrow_matches
            
            # Find matching teams (fuzzy matching)
            for match in all_matches:
                if (self._teams_match(match.home_team, home_team) and 
                    self._teams_match(match.away_team, away_team)):
                    return match
            
            self.logger.warning(f"No odds found for {home_team} vs {away_team}")
            return None
            
        except Exception as e:
            self.logger.error(f"Error scraping specific match odds: {e}")
            return None
    
    def _teams_match(self, team1: str, team2: str, threshold: float = 0.8) -> bool:
        """Check if two team names match with fuzzy matching"""
        from difflib import SequenceMatcher
        
        team1_clean = re.sub(r'[^\w\s]', '', team1.lower().strip())
        team2_clean = re.sub(r'[^\w\s]', '', team2.lower().strip())
        
        similarity = SequenceMatcher(None, team1_clean, team2_clean).ratio()
        return similarity >= threshold
    
    async def monitor_odds_changes(self, matches: List[str], interval_minutes: int = 15) -> Dict[str, List[OddsData]]:
        """Monitor odds changes for specific matches"""
        self.logger.info(f"Starting odds monitoring for {len(matches)} matches")
        
        odds_history = {match: [] for match in matches}
        
        try:
            while True:
                current_odds = await self.scrape_today_matches()
                
                for match_id in matches:
                    # Find current odds for this match
                    match_odds = next((odds for odds in current_odds if odds.match_id == match_id), None)
                    
                    if match_odds:
                        odds_history[match_id].append(match_odds)
                        
                        # Log significant odds changes
                        if len(odds_history[match_id]) > 1:
                            self._log_odds_changes(odds_history[match_id][-2], match_odds)
                
                # Wait before next scrape
                await asyncio.sleep(interval_minutes * 60)
                
        except KeyboardInterrupt:
            self.logger.info("Odds monitoring stopped")
        except Exception as e:
            self.logger.error(f"Error in odds monitoring: {e}")
        
        return odds_history
    
    def _log_odds_changes(self, old_odds: OddsData, new_odds: OddsData):
        """Log significant odds changes"""
        changes = []
        
        # Check 1X2 odds changes
        if old_odds.home_win_odds and new_odds.home_win_odds:
            change = abs(new_odds.home_win_odds - old_odds.home_win_odds)
            if change >= 0.1:  # 0.1 odds change threshold
                changes.append(f"Home: {old_odds.home_win_odds} -> {new_odds.home_win_odds}")
        
        if old_odds.draw_odds and new_odds.draw_odds:
            change = abs(new_odds.draw_odds - old_odds.draw_odds)
            if change >= 0.1:
                changes.append(f"Draw: {old_odds.draw_odds} -> {new_odds.draw_odds}")
        
        if old_odds.away_win_odds and new_odds.away_win_odds:
            change = abs(new_odds.away_win_odds - old_odds.away_win_odds)
            if change >= 0.1:
                changes.append(f"Away: {old_odds.away_win_odds} -> {new_odds.away_win_odds}")
        
        if changes:
            self.logger.info(f"Odds changes for {new_odds.home_team} vs {new_odds.away_team}: {', '.join(changes)}")
