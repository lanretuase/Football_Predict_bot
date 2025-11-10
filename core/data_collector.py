"""
Football Data Collector - Collects historical and real-time football data
"""
import asyncio
import aiohttp
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass
import time

@dataclass
class MatchData:
    """Data structure for match information"""
    match_id: str
    home_team: str
    away_team: str
    league: str
    date: datetime
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None
    btts_no_odds: Optional[float] = None

@dataclass
class TeamStats:
    """Team performance statistics"""
    team_name: str
    league: str
    matches_played: int
    wins: int
    draws: int
    losses: int
    goals_for: int
    goals_against: int
    form_last_5: List[str]  # ['W', 'L', 'D', 'W', 'W']
    home_form: Dict[str, int]
    away_form: Dict[str, int]
    avg_goals_scored: float
    avg_goals_conceded: float
    clean_sheets: int
    btts_percentage: float

class FootballDataCollector:
    """Collects football data from multiple sources"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.session = None
        
        # Free football APIs (you can add paid ones)
        self.api_endpoints = {
            'football_data': 'https://api.football-data.org/v4/',
            # Use RapidAPI gateway for API-Football with proper base URL
            'api_football': self.config.RAPIDAPI_BASE_URL,
            'free_football': 'https://api.openligadb.de/getmatchdata/',
        }
        
        # League mappings for different APIs - Updated with correct API-Football IDs
        self.league_mappings = {
            'Premier League': {'fd': 'PL', 'api': '39'},
            'La Liga': {'fd': 'PD', 'api': '140'},
            'Serie A': {'fd': 'SA', 'api': '135'},
            'Bundesliga': {'fd': 'BL1', 'api': '78'},
            'Ligue 1': {'fd': 'FL1', 'api': '61'},
            'Eredivisie': {'fd': 'DED', 'api': '88'},
            'Primeira Liga': {'fd': 'PPL', 'api': '94'},
            'MLS': {'fd': 'MLS', 'api': '253'},
            'Brazilian Serie A': {'fd': 'BSA', 'api': '71'},
            'Argentine Primera': {'fd': 'APD', 'api': '128'},
            'UEFA Champions League': {'fd': 'CL', 'api': '2'},
            'UEFA Europa League': {'fd': 'EL', 'api': '3'},
            # Additional active leagues
            'Championship': {'fd': 'ELC', 'api': '40'},
            'Liga MX': {'fd': 'LMX', 'api': '262'},
            'J1 League': {'fd': 'J1', 'api': '98'},
            'K League 1': {'fd': 'K1', 'api': '292'},
            'Chinese Super League': {'fd': 'CSL', 'api': '169'},
            'Indian Super League': {'fd': 'ISL', 'api': '323'},
        }
    
    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={'User-Agent': 'FootballPredictionBot/1.0'}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def collect_historical_data(self, leagues: List[str], days: int = 365) -> pd.DataFrame:
        """Collect historical match data for specified leagues"""
        self.logger.info(f"Collecting {days} days of historical data for {len(leagues)} leagues")
        
        all_matches = []
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        for league in leagues:
            try:
                matches = await self._fetch_league_matches(league, start_date, end_date)
                all_matches.extend(matches)
                await asyncio.sleep(1)  # Rate limiting
            except Exception as e:
                self.logger.error(f"Error collecting data for {league}: {e}")
        
        if not all_matches:
            self.logger.warning("No historical data collected")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame([match.__dict__ for match in all_matches])
        df['date'] = pd.to_datetime(df['date'])
        
        self.logger.info(f"Collected {len(df)} historical matches")
        return df
    
    async def _fetch_league_matches(self, league: str, start_date: datetime, end_date: datetime) -> List[MatchData]:
        """Fetch matches for a specific league"""
        matches = []
        
        # Try multiple data sources
        for source in ['football_data', 'api_football']:
            try:
                source_matches = await self._fetch_from_source(source, league, start_date, end_date)
                matches.extend(source_matches)
                break  # If successful, don't try other sources
            except Exception as e:
                self.logger.warning(f"Failed to fetch from {source} for {league}: {e}")
                continue
        
        return matches
    
    async def _fetch_from_source(self, source: str, league: str, start_date: datetime, end_date: datetime) -> List[MatchData]:
        """Fetch data from a specific source"""
        matches = []
        
        if source == 'football_data':
            matches = await self._fetch_football_data_org(league, start_date, end_date)
        elif source == 'api_football':
            matches = await self._fetch_from_api_football(league, start_date, end_date)
        
        return matches
    
    async def _fetch_football_data_org(self, league: str, start_date: datetime, end_date: datetime) -> List[MatchData]:
        """Fetch from football-data.org API"""
        matches = []
        
        if league not in self.league_mappings:
            return matches
        
        league_code = self.league_mappings[league]['fd']
        url = f"{self.api_endpoints['football_data']}competitions/{league_code}/matches"
        
        params = {
            'dateFrom': start_date.strftime('%Y-%m-%d'),
            'dateTo': end_date.strftime('%Y-%m-%d'),
            'status': 'FINISHED'
        }
        
        headers = {}
        # Use split API keys from config
        if getattr(self.config, 'FOOTBALL_DATA_ORG_KEY', ''):
            headers['X-Auth-Token'] = self.config.FOOTBALL_DATA_ORG_KEY
        
        try:
            async with self.session.get(url, params=params, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    for match in data.get('matches', []):
                        match_data = MatchData(
                            match_id=str(match['id']),
                            home_team=match['homeTeam']['name'],
                            away_team=match['awayTeam']['name'],
                            league=league,
                            date=datetime.fromisoformat(match['utcDate'].replace('Z', '+00:00')),
                            home_score=match['score']['fullTime']['home'],
                            away_score=match['score']['fullTime']['away']
                        )
                        matches.append(match_data)
                        
        except Exception as e:
            self.logger.error(f"Error fetching from football-data.org: {e}")
        
        return matches
    
    async def _fetch_from_api_football(self, leagues: List[str], start_date: datetime, end_date: datetime) -> List[MatchData]:
        """Fetch data from API-Football via RapidAPI"""
        matches = []
        
        if not self.config.RAPIDAPI_KEY:
            self.logger.warning("RAPIDAPI_KEY not configured, skipping API-Football")
            return matches
        
        headers = {
            'X-RapidAPI-Key': self.config.RAPIDAPI_KEY,
            'X-RapidAPI-Host': self.config.RAPIDAPI_HOST,
            'Accept': 'application/json'
        }
        
        for league in leagues:
            league_id = self.league_mappings.get(league, {}).get('api')
            if not league_id:
                self.logger.warning(f"No API-Football mapping for league: {league}")
                continue
            
            try:
                # Fetch fixtures for the league
                url = f"{self.config.RAPIDAPI_BASE_URL}fixtures"
                params = {
                    'league': league_id,
                    'season': start_date.year,
                    'from': start_date.strftime('%Y-%m-%d'),
                    'to': end_date.strftime('%Y-%m-%d')
                }
                
                self.logger.info(f"Fetching API-Football data for {league} (ID: {league_id})")
                
                async with self.session.get(url, headers=headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        if data.get('response'):
                            for fixture in data['response']:
                                try:
                                    match = self._parse_api_football_fixture(fixture, league)
                                    if match:
                                        matches.append(match)
                                except Exception as e:
                                    self.logger.error(f"Error parsing API-Football fixture: {e}")
                            
                            self.logger.info(f"Fetched {len(data['response'])} fixtures from API-Football for {league}")
                        else:
                            self.logger.warning(f"No fixtures returned from API-Football for {league}")
                    
                    elif response.status == 429:
                        self.logger.warning("API-Football rate limit exceeded, waiting...")
                        await asyncio.sleep(60)  # Wait 1 minute for rate limit
                    else:
                        self.logger.error(f"API-Football request failed with status {response.status}")
                        error_text = await response.text()
                        self.logger.error(f"Error response: {error_text}")
                
                # Rate limiting - API-Football allows 100 requests per day on free tier
                await asyncio.sleep(1)
                
            except Exception as e:
                self.logger.error(f"Error fetching from API-Football for {league}: {e}")
        
        self.logger.info(f"Total matches fetched from API-Football: {len(matches)}")
        return matches
    
    def _parse_api_football_fixture(self, fixture: dict, league: str) -> Optional[MatchData]:
        """Parse API-Football fixture data into MatchData object"""
        try:
            # Extract basic match info
            fixture_info = fixture.get('fixture', {})
            teams = fixture.get('teams', {})
            goals = fixture.get('goals', {})
            
            match_id = str(fixture_info.get('id', ''))
            home_team = teams.get('home', {}).get('name', '')
            away_team = teams.get('away', {}).get('name', '')
            
            # Parse match date
            date_str = fixture_info.get('date', '')
            if date_str:
                match_date = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            else:
                return None
            
            # Extract scores if available
            home_score = goals.get('home')
            away_score = goals.get('away')
            
            return MatchData(
                match_id=match_id,
                home_team=home_team,
                away_team=away_team,
                league=league,
                date=match_date,
                home_score=home_score,
                away_score=away_score
            )
            
        except Exception as e:
            self.logger.error(f"Error parsing API-Football fixture: {e}")
            return None
    
    async def get_upcoming_matches(self, leagues: List[str], days_ahead: int = 7) -> pd.DataFrame:
        """Get upcoming matches for prediction"""
        self.logger.info(f"Fetching upcoming matches for next {days_ahead} days")
        
        all_matches = []
        start_date = datetime.now()
        end_date = start_date + timedelta(days=days_ahead)
        
        for league in leagues:
            try:
                matches = await self._fetch_upcoming_league_matches(league, start_date, end_date)
                all_matches.extend(matches)
                await asyncio.sleep(1)
            except Exception as e:
                self.logger.error(f"Error fetching upcoming matches for {league}: {e}")
        
        if not all_matches:
            return pd.DataFrame()
        
        df = pd.DataFrame([match.__dict__ for match in all_matches])
        df['date'] = pd.to_datetime(df['date'])
        
        self.logger.info(f"Found {len(df)} upcoming matches")
        return df
    
    async def _fetch_upcoming_league_matches(self, league: str, start_date: datetime, end_date: datetime) -> List[MatchData]:
        """Fetch upcoming matches for a specific league"""
        matches = []
        
        if league not in self.league_mappings:
            return matches
        
        # Try football-data.org first
        try:
            league_code = self.league_mappings[league]['fd']
            url = f"{self.api_endpoints['football_data']}competitions/{league_code}/matches"
            
            params = {
                'dateFrom': start_date.strftime('%Y-%m-%d'),
                'dateTo': end_date.strftime('%Y-%m-%d'),
                'status': 'SCHEDULED'
            }
            
            headers = {}
            # Use split API keys from config
            if getattr(self.config, 'FOOTBALL_DATA_ORG_KEY', ''):
                headers['X-Auth-Token'] = self.config.FOOTBALL_DATA_ORG_KEY
            
            async with self.session.get(url, params=params, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    for match in data.get('matches', []):
                        match_data = MatchData(
                            match_id=str(match['id']),
                            home_team=match['homeTeam']['name'],
                            away_team=match['awayTeam']['name'],
                            league=league,
                            date=datetime.fromisoformat(match['utcDate'].replace('Z', '+00:00'))
                        )
                        matches.append(match_data)
                        
        except Exception as e:
            self.logger.error(f"Error fetching upcoming matches: {e}")
        
        # If no matches found or FD unavailable, try API-Football
        try:
            if not matches:
                api_league_id = self.league_mappings[league]['api']
                url = f"{self.config.RAPIDAPI_BASE_URL}fixtures"
                params = {
                    'league': api_league_id,
                    'from': start_date.strftime('%Y-%m-%d'),
                    'to': end_date.strftime('%Y-%m-%d'),
                    'status': 'NS'  # Not started
                }
                headers = {}
                if getattr(self.config, 'RAPIDAPI_KEY', ''):
                    headers['X-RapidAPI-Key'] = self.config.RAPIDAPI_KEY
                    headers['X-RapidAPI-Host'] = 'api-football-v1.p.rapidapi.com'
                async with self.session.get(url, params=params, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        for fixture in data.get('response', []):
                            dt_raw = fixture['fixture']['date']  # ISO string
                            try:
                                dt = datetime.fromisoformat(dt_raw.replace('Z', '+00:00'))
                            except Exception:
                                dt = pd.to_datetime(dt_raw, errors='coerce', utc=True).to_pydatetime()
                            match_data = MatchData(
                                match_id=str(fixture['fixture']['id']),
                                home_team=fixture['teams']['home']['name'],
                                away_team=fixture['teams']['away']['name'],
                                league=league,
                                date=dt
                            )
                            matches.append(match_data)
        except Exception as e:
            self.logger.error(f"Error fetching from API-Football for upcoming: {e}")
        
        return matches
    
    def calculate_team_stats(self, matches_df: pd.DataFrame) -> Dict[str, TeamStats]:
        """Calculate comprehensive team statistics"""
        self.logger.info("Calculating team statistics")
        
        team_stats = {}
        
        # Get unique teams
        teams = set(matches_df['home_team'].tolist() + matches_df['away_team'].tolist())
        
        for team in teams:
            # Get team matches
            home_matches = matches_df[matches_df['home_team'] == team].copy()
            away_matches = matches_df[matches_df['away_team'] == team].copy()
            
            # Calculate stats
            stats = self._calculate_individual_team_stats(team, home_matches, away_matches)
            team_stats[team] = stats
        
        self.logger.info(f"Calculated stats for {len(team_stats)} teams")
        return team_stats
    
    def _calculate_individual_team_stats(self, team: str, home_matches: pd.DataFrame, away_matches: pd.DataFrame) -> TeamStats:
        """Calculate stats for an individual team"""
        total_matches = len(home_matches) + len(away_matches)
        
        if total_matches == 0:
            return TeamStats(
                team_name=team,
                league='',
                matches_played=0,
                wins=0, draws=0, losses=0,
                goals_for=0, goals_against=0,
                form_last_5=[],
                home_form={'wins': 0, 'draws': 0, 'losses': 0},
                away_form={'wins': 0, 'draws': 0, 'losses': 0},
                avg_goals_scored=0.0,
                avg_goals_conceded=0.0,
                clean_sheets=0,
                btts_percentage=0.0
            )
        
        # Calculate results
        wins = draws = losses = 0
        goals_for = goals_against = 0
        clean_sheets = 0
        btts_matches = 0
        form = []
        
        # Home matches
        home_wins = len(home_matches[home_matches['home_score'] > home_matches['away_score']])
        home_draws = len(home_matches[home_matches['home_score'] == home_matches['away_score']])
        home_losses = len(home_matches[home_matches['home_score'] < home_matches['away_score']])
        
        home_gf = home_matches['home_score'].sum()
        home_ga = home_matches['away_score'].sum()
        home_cs = len(home_matches[home_matches['away_score'] == 0])
        
        # Away matches
        away_wins = len(away_matches[away_matches['away_score'] > away_matches['home_score']])
        away_draws = len(away_matches[away_matches['away_score'] == away_matches['home_score']])
        away_losses = len(away_matches[away_matches['away_score'] < away_matches['home_score']])
        
        away_gf = away_matches['away_score'].sum()
        away_ga = away_matches['home_score'].sum()
        away_cs = len(away_matches[away_matches['home_score'] == 0])
        
        # Totals
        wins = home_wins + away_wins
        draws = home_draws + away_draws
        losses = home_losses + away_losses
        goals_for = home_gf + away_gf
        goals_against = home_ga + away_ga
        clean_sheets = home_cs + away_cs
        
        # BTTS calculation
        home_btts = len(home_matches[(home_matches['home_score'] > 0) & (home_matches['away_score'] > 0)])
        away_btts = len(away_matches[(away_matches['home_score'] > 0) & (away_matches['away_score'] > 0)])
        btts_matches = home_btts + away_btts
        
        # Form calculation (last 5 matches)
        all_matches = pd.concat([home_matches, away_matches]).sort_values('match_date', ascending=False).head(5)
        
        for _, match in all_matches.iterrows():
            if match['home_team'] == team:
                if match['home_score'] > match['away_score']:
                    form.append('W')
                elif match['home_score'] == match['away_score']:
                    form.append('D')
                else:
                    form.append('L')
            else:
                if match['away_score'] > match['home_score']:
                    form.append('W')
                elif match['away_score'] == match['home_score']:
                    form.append('D')
                else:
                    form.append('L')
        
        return TeamStats(
            team_name=team,
            league=home_matches['league'].iloc[0] if len(home_matches) > 0 else away_matches['league'].iloc[0],
            matches_played=total_matches,
            wins=wins,
            draws=draws,
            losses=losses,
            goals_for=goals_for,
            goals_against=goals_against,
            form_last_5=form,
            home_form={'wins': home_wins, 'draws': home_draws, 'losses': home_losses},
            away_form={'wins': away_wins, 'draws': away_draws, 'losses': away_losses},
            avg_goals_scored=goals_for / total_matches if total_matches > 0 else 0,
            avg_goals_conceded=goals_against / total_matches if total_matches > 0 else 0,
            clean_sheets=clean_sheets,
            btts_percentage=(btts_matches / total_matches * 100) if total_matches > 0 else 0
        )
    
    def get_head_to_head(self, matches_df: pd.DataFrame, team1: str, team2: str, last_n: int = 10) -> pd.DataFrame:
        """Get head-to-head record between two teams"""
        h2h = matches_df[
            ((matches_df['home_team'] == team1) & (matches_df['away_team'] == team2)) |
            ((matches_df['home_team'] == team2) & (matches_df['away_team'] == team1))
        ].sort_values('date', ascending=False).head(last_n)
        
        return h2h
    
    async def get_live_match_data(self, match_id: str) -> Optional[MatchData]:
        """Get live match data for in-play betting"""
        # Implementation for live data would go here
        # This would require WebSocket connections or frequent API polling
        pass
